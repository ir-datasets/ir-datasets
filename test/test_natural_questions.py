import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from ir_datasets.datasets.natural_questions import NqManager
from ir_datasets.formats import GenericQuery, TsvQueries
from ir_datasets.util import StringFile


class _Shards(dict):
    def contents(self):
        return self


def _shard(qid, text):
    record = dict(example_id=qid, question_text=text, document_url='example',
                  long_answer_candidates=[], annotations=[])
    return StringFile(gzip.compress(json.dumps(record).encode()))


class TestNaturalQuestions(unittest.TestCase):
    def test_dev_queries_without_train(self):
        train = Mock(wraps=_shard(3, 'training'))
        shards = _Shards({
            'nq-dev-01': _shard(2, 'second'),
            'nq-dev-00': _shard(-1, 'first\tquestion'),
            'nq-train-00': train,
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'nq'
            ref = NqManager(shards, root).file_ref('dev.queries.tsv')
            queries = TsvQueries(ref)
            self.assertEqual(root / 'dev.queries.tsv', ref.path(force=False))
            self.assertFalse(root.exists())

            expected = [GenericQuery('-1', 'first question'), GenericQuery('2', 'second')]
            self.assertEqual(expected, list(queries.queries_iter()))
            train.stream.assert_not_called()
            self.assertFalse((root / 'docs.pklz4').exists())

            shards.clear()
            self.assertEqual('-1\tfirst question\n2\tsecond\n', queries.queries_path().read_text())
            self.assertEqual(expected, list(queries.queries_iter()))

    def test_incomplete_dev_queries_are_not_cached(self):
        shards = _Shards({
            'nq-dev-00': _shard(1, 'first'),
            'nq-dev-01': StringFile(gzip.compress(b'invalid json')),
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            queries = TsvQueries(NqManager(shards, root).file_ref('dev.queries.tsv'))
            with self.assertRaises(json.JSONDecodeError):
                queries.queries_path()
            self.assertEqual([], list(root.iterdir()))

            shards['nq-dev-01'] = _shard(2, 'second')
            self.assertEqual('1\tfirst\n2\tsecond\n', queries.queries_path().read_text())
