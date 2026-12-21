import unittest

from ir_datasets.formats import DocSource, DocSourceSeekableIter, GenericDoc, SourceDocIter


class MemorySource(DocSource):
    def __init__(self, *ids):
        self.docs = [GenericDoc(doc_id, '') for doc_id in ids]

    def __len__(self):
        return len(self.docs)

    def __iter__(self):
        return MemorySourceIter(self.docs)


class MemorySourceIter(DocSourceSeekableIter):
    def __init__(self, docs):
        self.docs = docs
        self.seek(0)

    def seek(self, pos):
        self.it = iter(self.docs[pos:])

    def __next__(self):
        return next(self.it)


class TestSourceDocIter(unittest.TestCase):
    def docs_source_iter(self):
        yield MemorySource('a', 'b')
        yield MemorySource('c', 'd')
        yield MemorySource('e', 'f')

    def test_source_boundaries(self):
        docs = SourceDocIter(self, slice(0, 6))
        full = list(SourceDocIter(self, slice(0, 6)))
        self.assertEqual(list(docs[:2]) + list(docs[2:4]) + list(docs[4:]), full)
        self.assertEqual(docs[2], full[2])
        self.assertEqual(list(docs[::4]), full[::4])
