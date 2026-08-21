import torch


# Ordered to match MSSP._families(). Appending is safe; reordering would
# silently reinterpret every already-saved history.
FAMILY_TYPES = [
    ('lin', 'lin_cross_selection'),
    ('quad', 'quad_cross_selection'),
    ('pow', 'pow_cross_selection'),
]


class ModelGraph:
    def __init__(self, history, i):
        # FIXME if early stopping - the best epoch shouldn't be the last one (due to patience)
        max_ep = max([h['epoch'] for h in history])
        self.nodes = {}
        self.head = Node(max_ep, history, i, self)
        self.nodes["head"] = self.head

    def predict(self, X):
        return torch.vmap(self.head.predict)(X)


class Node:
    def __init__(self, epoch, history, i, graph):
        self.epoch = epoch
        self.graph = graph
        self._build_node(history, i)
        self.key = (epoch, i, self.cross)

    def _build_node(self, history, i):
        # Must match MSSP._families() order: compute_scores concatenates the
        # families in this sequence, and best_i indexes into that concatenation.
        records = []
        for name, htype in FAMILY_TYPES:
            found = [
                h for h in history
                if h['epoch'] == self.epoch and h['type'] == htype
            ]
            if found:
                records.append((name, found[0]))

        best_i = [h for h in history if h['epoch'] == self.epoch and h['type'] == 'best_selection'][0]['mask'][i]

        self.coef_ = torch.cat([r['coef'] for _, r in records], dim=0)[best_i]
        self.intercept_ = torch.cat([r['intercept'] for _, r in records], dim=0)[best_i]
        self.i = torch.cat([r['i'] for _, r in records], dim=0)[best_i].item()
        self.j = torch.cat([r['j'] for _, r in records], dim=0)[best_i].item()

        # Walk the concatenation boundaries to find which family owns best_i.
        offset = 0
        for name, record in records:
            if best_i < offset + len(record['mask']):
                self.cross, family = name, record
                break
            offset += len(record['mask'])

        if self.cross == 'pow':
            # Same per-column shift training used before log() -- the fitted
            # coef_/intercept_ are only valid against that shifted input.
            shift_i = family['shift'][self.i]
            shift_j = family['shift'][self.j]
            self.fn_in_left = lambda x, s=shift_i: torch.log(x + s)
            self.fn_in_right = lambda x, s=shift_j: torch.log(x + s)
            self.fn_out = lambda x: torch.exp(x)
        else:
            self.fn_in_left = self.fn_in_right = lambda x: x
            self.fn_out = lambda x: x

        if self.epoch > 0:
            lkey = (self.epoch - 1, self.i, self.cross)
            rkey = (self.epoch - 1, self.j, self.cross)
            lchild = self.graph.nodes.get(
                lkey,
                Node(self.epoch - 1, history, self.i, self.graph)
            )
            rchild = self.graph.nodes.get(
                rkey,
                Node(self.epoch - 1, history, self.j, self.graph)
            )
        else:
            lkey = (self.i)
            rkey = (self.j)
            lchild = self.graph.nodes.get(
                lkey,
                PrimitiveNode(history, self.i)
            )
            rchild = self.graph.nodes.get(
                rkey,
                PrimitiveNode(history, self.j)
            )

        self.graph.nodes[lkey] = lchild
        self.graph.nodes[rkey] = rchild
        self.left_child = lchild
        self.right_child = rchild

    def predict(self, x):
        '''
        One formula for every family. coef_ is always 5 wide; 'lin' and 'pow'
        leave the quadratic terms at zero, so this reduces exactly to the
        plane they were fitted as.
        '''
        f1 = self.fn_in_left(self.left_child.predict(x))
        f2 = self.fn_in_right(self.right_child.predict(x))
        y = (
            self.intercept_
            + self.coef_[0] * f1
            + self.coef_[1] * f2
            + self.coef_[2] * f1 * f1
            + self.coef_[3] * f2 * f2
            + self.coef_[4] * f1 * f2
        )
        return self.fn_out(y)


class PrimitiveNode:
    def __init__(self, history, i):
        self.i = i
        self.key = i
        self._build_node(history)

    def _build_node(self, history):
        params = [h for h in history if h['type'] == 'primitives'][0]
        self.coef_, self.intercept_, self.fn, self.col_i = params['params'][self.i]
        _lin = lambda x: x
        _log = lambda x: torch.log(x)
        _exp = lambda x: torch.exp(x)
        _rec = lambda x: 1/x
        self.fn_in, self.fn_out = {
            'lin': (_lin, _lin),
            'lgn': (_log, _lin),
            'xpy': (_lin, _exp),
            'pow': (_log, _exp),
            'rex': (_rec, _lin),
            'rey': (_lin, _rec),
            'sqr': (_lin, lambda x: x**2),
            'snx': (lambda x: torch.sin(x), _lin),
        }.get(self.fn)

    def predict(self, x):
        y = self.coef_ * self.fn_in(x[self.col_i]) + self.intercept_
        return self.fn_out(y)
