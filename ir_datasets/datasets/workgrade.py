import ir_datasets
from ir_datasets.datasets.base import Dataset, YamlDocumentation
from ir_datasets.formats import (
    BaseDocs,
    BaseQrels,
    BaseQueries,
    BaseScoredDocs,
    GenericDoc,
    GenericQuery,
    GenericScoredDoc,
    TrecQrel,
)
from ir_datasets.indices import PickleLz4FullStore, DEFAULT_DOCSTORE_OPTIONS

_logger = ir_datasets.log.easy()

NAME = 'workgrade'

QREL_DEFS = {
    1: 'relevant (judged only within the 4 candidate notes in scoreddocs for each query; notes outside those 4 candidates are unjudged)',
}


def _parquet_iter(path):
    pq = ir_datasets.lazy_libs.pyarrow_parquet()
    batch_size = 64
    with pq.ParquetFile(path) as parquet_file:
        for record_batch in parquet_file.iter_batches(batch_size=batch_size):
            for d in record_batch.to_pylist():
                yield d


class WorkgradeDocs(BaseDocs):
    def __init__(self, name, dlc):
        super().__init__()
        self._name = name
        self._dlc = dlc

    def docs_iter(self):
        return iter(self.docs_store())

    def _docs_iter(self):
        for d in _parquet_iter(self._dlc.path()):
            yield GenericDoc(d['id'], d['text'])

    def docs_cls(self):
        return GenericDoc

    def docs_store(self, field='doc_id', options=DEFAULT_DOCSTORE_OPTIONS):
        return PickleLz4FullStore(
            path=f'{ir_datasets.util.home_path()/NAME/self._name}/docs.pklz4',
            init_iter_fn=self._docs_iter,
            data_cls=self.docs_cls(),
            lookup_field=field,
            index_fields=['doc_id'],
            count_hint=ir_datasets.util.count_hint(f'{NAME}/{self._name}'),
            options=options,
        )

    def docs_count(self):
        if self.docs_store().built():
            return self.docs_store().count()

    def docs_namespace(self):
        return f'{NAME}/{self._name}'

    def docs_lang(self):
        return 'en'


class WorkgradeQueries(BaseQueries):
    def __init__(self, name, dlc):
        super().__init__()
        self._name = name
        self._dlc = dlc

    def queries_iter(self):
        for d in _parquet_iter(self._dlc.path()):
            yield GenericQuery(d['id'], d['text'])

    def queries_cls(self):
        return GenericQuery

    def queries_namespace(self):
        return f'{NAME}/{self._name}'

    def queries_lang(self):
        return 'en'


class WorkgradeQrels(BaseQrels):
    def __init__(self, qrels_dlc, qrels_defs):
        super().__init__()
        self._qrels_dlc = qrels_dlc
        self._qrels_defs = qrels_defs

    def qrels_path(self):
        return self._qrels_dlc.path()

    def qrels_iter(self):
        for d in _parquet_iter(self.qrels_path()):
            yield TrecQrel(d['query-id'], d['corpus-id'], int(d['score']), '0')

    def qrels_cls(self):
        return TrecQrel

    def qrels_defs(self):
        return self._qrels_defs


class WorkgradeScoredDocs(BaseScoredDocs):
    """
    Provides the 4 ordered candidate notes per query from ``top_ranked/test.parquet``.

    The ``score`` field is an order-preserving rank proxy only (``4.0, 3.0, 2.0, 1.0``
    per query) and is explicitly not a model score. Relevance in ``qrels`` is judged
    only within each query's 4 candidates.
    """
    def __init__(self, scoreddocs_dlc):
        super().__init__()
        self._scoreddocs_dlc = scoreddocs_dlc

    def scoreddocs_path(self):
        return self._scoreddocs_dlc.path()

    def scoreddocs_iter(self):
        for d in _parquet_iter(self.scoreddocs_path()):
            query_id = d['query-id']
            corpus_ids = d['corpus-ids']
            num_candidates = len(corpus_ids)
            for idx, doc_id in enumerate(corpus_ids):
                # Order-preserving rank proxy only (4.0, 3.0, 2.0, 1.0 per query);
                # explicitly not model scores.
                yield GenericScoredDoc(query_id, doc_id, float(num_candidates - idx))

    def scoreddocs_cls(self):
        return GenericScoredDoc


def _init():
    base_path = ir_datasets.util.home_path() / NAME
    dlc = ir_datasets.util.DownloadConfig.context(NAME, base_path)
    documentation = YamlDocumentation(f'docs/{NAME}.yaml')

    base = Dataset(documentation('_'))

    subset_name = 'note-reranking'
    subsets = {
        subset_name: Dataset(
            WorkgradeDocs(subset_name, dlc[f'{subset_name}/docs']),
            WorkgradeQueries(subset_name, dlc[f'{subset_name}/queries']),
            WorkgradeQrels(dlc[f'{subset_name}/qrels'], QREL_DEFS),
            WorkgradeScoredDocs(dlc[f'{subset_name}/scoreddocs']),
            documentation(subset_name),
        )
    }

    ir_datasets.registry.register(NAME, base)
    for s in sorted(subsets):
        ir_datasets.registry.register(f'{NAME}/{s}', subsets[s])

    return base, subsets


base, subsets = _init()
