"""Checks for the native versus lossless ABBA comparison."""
import unittest

from bench.nemochonk_kernels import trunk_stats as stats


class ColdTiming(unittest.TestCase):
    def samples(self, a=9, b=8):
        lines = ['parity layers.1.w.weight/1 rows=9216 ulp=0']
        for i in range(8):
            for arm in ('BA' if i%2 else 'AB'):
                lines.append(f'sample layers.1.w.weight/1 {i} {arm} ms={a if arm=="A" else b} MHz=2800 W=106')
        return lines

    def test_both_directions(self):
        result = stats.pairs(self.samples())['layers.1.w.weight/1']
        self.assertEqual(result.wins, 8)
        self.assertAlmostEqual(result.percent, 100/9)
        self.assertLess(stats.pairs(self.samples(8,9))['layers.1.w.weight/1'].percent, 0)

    def test_missing_or_bad_data(self):
        good = self.samples()
        for bad in [good[1:], good[:-1], good+good[-1:], [good[0],good[2],good[1],*good[3:]],
                    [good[0].replace('ulp=0','ulp=1'),*good[1:]], self.samples(b='nan')]:
            with self.assertRaises(ValueError):
                stats.pairs(bad)

    def test_wrong_matrix_identity_or_incomplete_shards(self):
        fake = [stats.Matrix('layers.999.not_a_real_matrix.weight',9216,3072,56623104,39281782,0)]
        with self.assertRaisesRegex(ValueError,'identity'):
            stats.inventory(fake,[(1,153),(2,144),(3,123)])
        with self.assertRaisesRegex(ValueError,'shard'):
            stats.inventory(fake,[(1,153),(2,144)])

    def test_gate(self):
        self.assertFalse(stats.original_gate(9216,3072))
        self.assertTrue(stats.original_gate(2560,6144))
        self.assertFalse(stats.original_gate(2048,4096))
        self.assertFalse(stats.original_gate(3072,1536))
        self.assertTrue(stats.original_gate(262144,3072))

    def test_reject_malformed_payload(self):
        with self.assertRaises(ValueError):
            stats.fields(['ulp=1','ulp=0'])
        for packed, raw_rows in [(1,0), (10404,-1), (10404,2), (10402,1)]:
            with self.assertRaises(ValueError):
                stats.Matrix('x',1,3072,6144,packed,raw_rows).validate()
        stats.Matrix('x',1,3072,6144,10404,1).validate()

    def test_require_all_widths(self):
        record = stats.Matrix('x',9216,3072,56623104,39281782,0)
        win = stats.pairs(self.samples())['layers.1.w.weight/1']
        loss = stats.pairs(self.samples(9,10))['layers.1.w.weight/1']
        self.assertTrue(record.candidate([win]*4))
        self.assertFalse(record.candidate([win,win,win,loss]))
        self.assertFalse(record.candidate([win]))


if __name__ == '__main__':
    unittest.main()
