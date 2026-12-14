import unittest
from collections import defaultdict

import ir_datasets
from ir_datasets.formats import GenericDoc, GenericQuery, GenericScoredDoc, TrecQrel

from .base import DatasetIntegrationTest


class TestWorkgrade(DatasetIntegrationTest):
    def test_docs(self):
        self._test_docs('workgrade/note-reranking', count=360, items={
            0: GenericDoc('006a48de27d0617fd729', 'Western region W tests the checkout wording on established discounts after rollout.'),
            9: GenericDoc('060ff0468cfe7887ac4d', 'Needs XML invoices for usage charges. PDF copies are archived separately.'),
            359: GenericDoc('ffae06bedecd67f7490f', 'Group Z also reviews the uniform reimbursement schedule outside payroll.'),
        })

    def test_queries(self):
        self._test_queries('workgrade/note-reranking', count=360, items={
            0: GenericQuery('014309c6232ad09ccb85', 'Distribution time for acquisition costs before the new reconciliation schedule'),
            9: GenericQuery('0a91043b6a87b371cb67', 'Separate queue for billing replay jobs'),
            359: GenericQuery('ff9c15f489b124becd2b', 'Shortlist view used at the start of the property search'),
        })

    def test_qrels(self):
        self._test_qrels('workgrade/note-reranking', count=360, items={
            0: TrecQrel('014309c6232ad09ccb85', '90d0b454e03ffeec9391', 1, '0'),
            9: TrecQrel('0a91043b6a87b371cb67', '289537480b2c13a03e3f', 1, '0'),
            359: TrecQrel('ff9c15f489b124becd2b', 'c3bd8d5b3989f6fd6fb3', 1, '0'),
        })

    def test_scoreddocs(self):
        self._test_scoreddocs('workgrade/note-reranking', count=1440, items={
            0: GenericScoredDoc('014309c6232ad09ccb85', 'a0a1daa18fd0a10b0728', 4.0),
            9: GenericScoredDoc('022e3f5d9df20414b27a', 'f667785a8a8e4e396435', 3.0),
            1439: GenericScoredDoc('ff9c15f489b124becd2b', '25cc0817dd5d7e73320c', 1.0),
        })

    def test_candidate_order(self):
        dataset = ir_datasets.load('workgrade/note-reranking')
        scores = list(dataset.scoreddocs_iter())
        queries = [q.query_id for q in dataset.queries_iter()]
        doc_ids = {d.doc_id for d in dataset.docs_iter()}
        qrels = dataset.qrels_dict()
        self.assertEqual(len(doc_ids), 360)
        self.assertEqual(len(set(queries)), 360)
        self.assertEqual(len(scores), 4 * len(queries))
        self.assertEqual(set(queries), set(qrels))

        # Each group of four preserves the original file order. The scores encode rank.
        pq = ir_datasets.lazy_libs.pyarrow_parquet()
        with pq.ParquetFile(dataset.scoreddocs_path()) as source:
            rows = {r['query-id']: r['corpus-ids'] for r in source.read().to_pylist()}
        self.assertEqual(set(queries), set(rows))
        for i, qid in enumerate(queries):
            block = scores[i * 4 : i * 4 + 4]
            self.assertEqual([s.query_id for s in block], [qid] * 4)
            self.assertEqual([s.doc_id for s in block], rows[qid])
            self.assertEqual([s.score for s in block], [4.0, 3.0, 2.0, 1.0])
            self.assertEqual(len(set(rows[qid]) & doc_ids), 4)
            self.assertEqual(list(qrels[qid].values()), [1])
            self.assertIn(next(iter(qrels[qid])), rows[qid])

    def test_fixed_position_baseline(self):
        dataset = ir_datasets.load('workgrade/note-reranking')
        qrels = dataset.qrels_dict()
        candidates = defaultdict(list)
        for item in dataset.scoreddocs_iter():
            candidates[item.query_id].append(item.doc_id)

        # Each of the four notes answers exactly one question in its account.
        groups = defaultdict(list)
        for qid, notes in candidates.items():
            groups[tuple(notes)].append(next(iter(qrels[qid])))
        self.assertEqual(len(groups), 90)
        self.assertEqual(len(set().union(*groups)), 360)
        for notes, answers in groups.items():
            self.assertCountEqual(notes, answers)
        for position in range(4):
            with self.subTest(position=position):
                hits = sum(notes[position] in qrels[qid] for qid, notes in candidates.items())
                self.assertEqual(hits, 90)


if __name__ == '__main__':
    unittest.main()
