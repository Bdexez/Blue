"""CUDA graphs du décodage : capture et rejeu des segments de forme fixe, caches KV de capacité fixe.

``DecodeGraphs`` capture une fois puis rejoue les segments d'un pas de décodage (blocs, pas entier) ;
``decode_graphs`` les active pendant ``Blue.generate`` et ``active_graphs`` les rend aux modules.
"""

from contextlib import contextmanager
from typing import NamedTuple

import torch


# CUDA graphs du décodage : la seconde moitié de chaque bloc (attention croisée, experts) a des
# formes fixes pour un token et, servie par les noyaux sans synchronisation, se capture une fois
# par génération puis se rejoue en un seul lancement. Désactivable pour les tests.
USE_DECODE_GRAPHS = True
# Nombre de tokens demandés à partir duquel une génération capture ses graphes (ensuite réutilisés d'un appel à
# l'autre). Premier appel, avec ou sans capture : small (pas entier en un graphe) 41 contre 22 ms pour 2 tokens,
# 49 contre 62 pour 8, 61 contre 117 pour 16 ; hyper 1 180 contre 1 120 ms pour 6 tokens, 1 272 contre 1 490 pour 8.
DECODE_GRAPH_MIN_TOKENS = 8
_active = None  # DecodeGraphs actifs (decode_graphs) ou None.


# Positions libres des caches KV de capacité fixe (et capacité minimale des couches globales).
STATIC_KV_SLACK = 64
# Tampons gardés par couche et emplacement de cache (formes et lignées de cache successives).
STATIC_KV_BUFFERS = 8


class _ViewCache(NamedTuple):
    key: torch.Tensor
    value: torch.Tensor
    valid: torch.Tensor
    start_pos: int


class _StaticKV:
    """Cache KV de capacité fixe d'une couche au décodage rejoué : positions [start_pos, start_pos + length[
    dans l'ordre, rangées en tête des tampons ; ``start`` est start_pos en tenseur (entrée fixe des graphes)."""

    def __init__(self, cache, capacity, context=()):
        b, h, _, d = cache.key.shape
        self.key = cache.key.new_zeros(b, h, capacity, d)
        self.value = cache.value.new_zeros(b, h, capacity, cache.value.size(-1))
        self.valid = cache.valid.new_zeros(b, capacity)
        self.start = torch.zeros(1, dtype=torch.long, device=cache.key.device)
        self.context = None
        self.load(cache, context)

    def load(self, cache, context=()):
        """Recopier ``cache`` en tête des tampons, et le contexte de l'attention croisée (constant pendant la
        génération) dans des copies persistantes, entrées fixes des graphes."""
        same = self.context is not None and len(self.context) == len(context) and all(
            (a is None) == (b is None) and (a is None or (a.shape == b.shape and a.dtype == b.dtype))
            for a, b in zip(self.context, context))
        if same:
            for copy, value in zip(self.context, context):
                if copy is not None:
                    copy.copy_(value)
        else:
            self.context = tuple(None if value is None else value.clone() for value in context)
        t = cache.key.size(-2)
        self.key[:, :, :t] = cache.key
        self.value[:, :, :t] = cache.value
        self.valid[:, :t] = cache.valid
        self.valid[:, t:] = False
        self.length, self.start_pos = t, cache.start_pos
        self.start.fill_(cache.start_pos)
        self.epoch = None

    def holds(self, cache):
        """``cache`` est la vue de ces tampons, sans écriture depuis (le pas suivant peut s'y ajouter)."""
        return (cache.key.data_ptr() == self.key.data_ptr() and cache.key.size(-2) == self.length
                and cache.key.shape[:2] == self.key.shape[:2])

    def compact(self, keep):
        """Ne garder que les ``keep`` dernières positions, ramenées en tête (même adresse : graphes valides)."""
        drop = self.length - keep
        self.key[:, :, :keep] = self.key[:, :, drop:self.length].clone()
        self.value[:, :, :keep] = self.value[:, :, drop:self.length].clone()
        self.valid[:, :keep] = self.valid[:, drop:self.length].clone()
        self.valid[:, keep:] = False
        self.length, self.start_pos = keep, self.start_pos + drop
        self.start.fill_(self.start_pos)

    def reorder(self, index):
        """Lignes ``index`` du lot (faisceaux retenus), en place : la vue du cache et les graphes restent valides."""
        n = self.length
        self.key[:, :, :n] = self.key[:, :, :n].index_select(0, index)
        self.value[:, :, :n] = self.value[:, :, :n].index_select(0, index)
        self.valid[:, :n] = self.valid[:, :n].index_select(0, index)

    def view(self):
        n = self.length
        return self.key[:, :, :n], self.value[:, :, :n], self.valid[:, :n], None, None


class DecodeGraphs:
    """Graphes de décodage d'un modèle, par bloc et par forme, conservés d'une génération à l'autre.

    ``allow_capture`` faux (génération courte) : les graphes existants sont rejoués, mais aucun nouveau
    n'est capturé.
    """

    def __init__(self):
        self.entries = {}
        self.allow_capture = True
        # Caches KV de capacité fixe (boucle d'échantillonnage de ``generate``, ``static_kv``), par couche et
        # emplacement de cache : le cœur de l'attention est alors rejoué en graphe lui aussi.
        self.static_kv = False
        self.kv = {}
        self.kv_epoch = 0  # Génération en cours : un tampon d'une génération passée peut être réutilisé.
        self.step = {}
        # Une mémoire commune à tous les graphes (par GPU), qui ne contient que leurs temporaires : chaque graphe
        # recopie ses sorties, dans le graphe même, vers des tampons alloués hors de cette mémoire. Les
        # temporaires ne servent que pendant le rejeu de leur graphe ; une sortie placée dans les temporaires
        # d'un autre graphe serait écrasée par son rejeu avant d'être lue (``v_first`` de la première couche,
        # lu par les suivantes). Une mémoire par graphe gardait au moins 20 Mio chacune (espace de travail de
        # cuBLASLt alloué à chaque produit capturé) : 2 Gio pour les 96 graphes du décodage de ``hyper``.
        self.pools = {}

    def run(self, key, function, inputs, fixed, *, keep=(), **options):
        """Résultat de ``function(*inputs, *fixed, **options)``, rejoué en graphe si possible.

        ``inputs`` (tenseurs ou None) sont recopiés à chaque appel ; ``fixed`` sont lus en place et doivent
        rester les mêmes tenseurs (une autre adresse provoque une nouvelle capture). Les sorties
        d'indices ``keep``, conservées au-delà du passage (états du cache), sont recopiées hors du graphe :
        un autre passage du même bloc (itération latente, guidage sans contexte) rejoue le même graphe.
        """
        shapes = tuple(None if t is None else (tuple(t.shape), t.dtype) for t in inputs)
        key = (key, shapes)
        sources = tuple(None if t is None else t.data_ptr() for t in fixed)  # MLA croisée : valeurs None.
        entry = self.entries.get(key)
        if isinstance(entry, dict) and entry["sources"] != sources:
            entry = None  # Entrée fixe remplacée (table RoPE agrandie) : nouvelle capture.
        if entry is None:
            if not self.allow_capture:
                return function(*inputs, *fixed, **options)
            entry = self.entries[key] = self._capture(function, inputs, fixed, options, sources)
        if entry == "eager":
            return function(*inputs, *fixed, **options)
        for buffer, value in zip(entry["inputs"], inputs):
            if buffer is not None:
                buffer.copy_(value)
        entry["graph"].replay()
        out = entry["out"]
        if keep:
            out = tuple(value.clone() if index in keep and value is not None else value
                        for index, value in enumerate(out))
        return out

    def step_tensors(self, offset, batch, device):
        """Position du pas et validité (toutes vraies : décodage dense) communes aux blocs rejoués sur caches KV
        fixes : toujours les mêmes tenseurs (entrées fixes des graphes, sans copie par bloc), la position y est
        écrite une fois par pas."""
        entry = self.step.get((device, batch))
        if entry is None:
            entry = self.step[(device, batch)] = [torch.full((1,), offset, dtype=torch.long, device=device),
                                                  torch.ones(batch, 1, dtype=torch.bool, device=device), offset]
        elif entry[2] != offset:
            entry[0].fill_(offset)
            entry[2] = offset
        return entry[0], entry[1]

    def reorder_kv(self, cache, index):
        """Réordonner en place les lignes du tampon dont ``cache`` est la vue ; faux si aucun ne la contient."""
        for buffers in self.kv.values():
            for buffer in buffers:
                if buffer.epoch == self.kv_epoch and buffer.holds(cache):
                    buffer.reorder(index)
                    return True
        return False

    def kv_buffer(self, key, cache, window, context=()):
        """Indice et tampons KV de ``key`` prêts à recevoir le token suivant de ``cache``.

        Un tampon qui contient déjà ``cache`` (sa vue, sans écriture depuis) le prolonge ; sinon ``cache`` est
        recopié dans un tampon inutilisé pendant cette génération (jamais dans celui d'un autre cache vivant :
        le guidage sans contexte fait passer deux caches par chaque couche), ou dans un nouveau tampon.
        """
        buffers = self.kv.setdefault(key, [])
        index = next((i for i, b in enumerate(buffers) if b.holds(cache)), None)
        if index is None:
            length = cache.key.size(-2)
            # Couches à fenêtre : window - 1 positions utiles et STATIC_KV_SLACK de marge avant compactage ;
            # couches globales : puissance de deux, doublée quand elle est pleine (nouvelle capture).
            capacity = max((window - 1 + STATIC_KV_SLACK) if window else max(STATIC_KV_SLACK, 1 << length.bit_length()),
                           length + 1)
            index = next((i for i, b in enumerate(buffers) if b.epoch != self.kv_epoch
                          and b.key.shape[:2] == cache.key.shape[:2] and b.key.size(-1) == cache.key.size(-1)
                          and b.key.dtype == cache.key.dtype and b.key.size(2) >= capacity), None)
            if index is None:
                stale = [i for i, b in enumerate(buffers) if b.epoch != self.kv_epoch]
                if len(buffers) >= STATIC_KV_BUFFERS and stale:
                    # Formes successives (tailles de lot) : le tampon inutilisé depuis le plus longtemps est remplacé
                    # à son indice (nouvelle adresse : son graphe sera recapturé), au lieu d'accumuler la mémoire.
                    index = min(stale, key=lambda i: -1 if buffers[i].epoch is None else buffers[i].epoch)
                    buffers[index] = _StaticKV(cache, capacity, context)
                else:
                    buffers.append(_StaticKV(cache, capacity, context))
                    index = len(buffers) - 1
            else:
                buffers[index].load(cache, context)
        buffer = buffers[index]
        if buffer.length == buffer.key.size(2):
            if window and window - 1 < buffer.length:
                buffer.compact(window - 1)
            else:
                buffer = buffers[index] = _StaticKV(_ViewCache(*buffer.view()[:3], buffer.start_pos),
                                                    2 * buffer.key.size(2), buffer.context)
        buffer.epoch = self.kv_epoch
        return index, buffer

    def _capture(self, function, inputs, fixed, options, sources):
        buffers = tuple(None if t is None else t.clone() for t in inputs)

        def run():
            return function(*buffers, *fixed, **options)

        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):  # Échauffement : tables d'adresses et allocations hors capture.
                    expected = run()
            torch.cuda.current_stream().wait_stream(side)
            # Tampons de sortie hors de la mémoire du graphe (voir __init__).
            out = tuple(None if t is None else torch.empty_like(t) for t in expected)
            device = torch.cuda.current_device()
            if device not in self.pools:
                self.pools[device] = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pools[device]):
                for buffer, value in zip(out, run()):
                    if buffer is not None:
                        buffer.copy_(value)
            graph.replay()
            same = all((a is None and b is None) or (a is not None and b is not None
                                                     and torch.allclose(a, b, rtol=1e-4, atol=1e-5))
                       for a, b in zip(out, expected))
        except Exception:  # noqa: BLE001 - toute capture impossible retombe sur l'exécution normale,
            # qui relance le même calcul (une vraie erreur du segment y réapparaît).
            same = False
        if not same:
            return "eager"
        return dict(inputs=buffers, graph=graph, out=out, sources=sources)


@contextmanager
def decode_graphs(enabled, graphs=None, *, allow_capture=True):
    """Activer pendant un bloc ``with`` les graphes ``graphs`` (nouveaux si None), sans effet si ``enabled`` est faux."""
    global _active
    previous = _active
    _active = (graphs if graphs is not None else DecodeGraphs()) if enabled else None
    if _active is not None:
        _active.allow_capture = allow_capture
    try:
        yield
    finally:
        _active = previous


def active_graphs():
    """Graphes de décodage actifs (dans ``decode_graphs``), ou None."""
    return _active
