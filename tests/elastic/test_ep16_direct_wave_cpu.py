import unittest
import ep16_largebs_tree_checks as checks

class TopologyTests(checks.TreeChecks):
    topology = 'direct'

if __name__ == '__main__':
    unittest.main()
