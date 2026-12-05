import hashlib
import unittest


class InfrastructureTest(unittest.TestCase):
    def test_sha256_reference(self):
        self.assertEqual(
            hashlib.sha256(b'abc').hexdigest(),
            'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
        )


if __name__ == '__main__':
    unittest.main()
