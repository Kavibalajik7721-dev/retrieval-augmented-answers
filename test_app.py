import unittest
from app import chunk_text,build_chunks,cosine
class Tests(unittest.TestCase):
    def test_chunking(self):
        self.assertEqual(chunk_text("one two three four five",3,1)[0],"one two three")
    def test_source(self):
        c=build_chunks([("guide.txt","Python is useful.")])[0]
        self.assertEqual(c.source,"guide.txt"); self.assertEqual(c.chunk_id,0)
    def test_cosine(self):
        self.assertAlmostEqual(cosine([1,0],[1,0]),1.0)
        self.assertAlmostEqual(cosine([1,0],[0,1]),0.0)
if __name__=="__main__": unittest.main()
