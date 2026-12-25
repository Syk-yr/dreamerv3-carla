"""Independent forward oracle using the original checkpoint's array layout."""
import numpy as np


def softmax(x):
    x = np.exp(x-x.max(axis=-1, keepdims=True))
    return x/x.sum(axis=-1, keepdims=True)


def sigmoid(x):
    return 1/(1+np.exp(-x))


def take(x, a):
    time, batch = a.shape
    return x[np.arange(time)[:,None], np.arange(batch)[None,:], a]


def logsign(x):
    return np.sign(x)*np.log1p(np.abs(x))


def pair(x):
    return np.concatenate((x[:-1], x[1:]), axis=-1)


class Reference:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.weights = {k: f[k] for k in f.files}

    def linear(self, x, name):
        return x @ self.weights[name+'/w'] + self.weights[name+'/b']

    def mlp(self, x, name, layers=2):
        for i in range(layers):
            x = self.linear(x, name+f'/~/linear_{i}')
            if i < layers-1:
                x = np.maximum(x, 0)
        return x

    def pool(self, x, name, layers=2):
        for i in range(layers):
            avg = np.broadcast_to(x.mean(axis=2, keepdims=True), x.shape)
            source = name+'/conv1_d'+(f'_{i}' if i else '')
            x = np.concatenate((x, avg), axis=-1) @ self.weights[source+'/w'][0] + self.weights[source+'/b']
            x = np.maximum(x, 0)
        return x

    def cell(self, x, state, prefix):
        h, c = state
        gates = self.linear(np.concatenate((x, h), axis=-1), prefix+'/linear')
        i, g, f, o = np.split(gates, 4, axis=-1)
        c = sigmoid(f+1)*c+sigmoid(i)*np.tanh(g)
        h = sigmoid(o)*np.tanh(c)
        return h, c

    def inputs(self, r, prefix):
        a = r['actions'][:-1]
        current, target, extra = r['agent_out'], r['extra_from_rule']['target_out'], r['extra_from_rule']
        pi = softmax(current['logits'])
        target_pi = softmax(target['logits'])
        mu = softmax(r['behaviour_agent_out']['logits'])
        y = self.mlp(softmax(current['y']), prefix+'mlp')
        target_y = self.mlp(softmax(target['y']), prefix+'mlp')
        z = self.mlp(softmax(current['z']), prefix+'mlp_1')
        target_z = self.mlp(softmax(target['z']), prefix+'mlp_1')
        scalar = lambda x: x[...,None]
        base = [scalar(take(pi[:-1], a)), scalar(take(mu[:-1], a)), scalar(logsign(r['rewards'])),
                scalar(1-r['is_terminal'].astype(np.float32)), pair(scalar(logsign(extra['v_scalar']))),
                scalar(logsign(extra['adv'])), scalar(extra['normalized_adv']), scalar(take(target_pi[:-1], a)),
                pair(y), pair(target_y), take(z[:-1], a), pair((z*pi[...,None]).sum(axis=2)),
                pair(z.max(axis=2)), take(target_z[:-1], a), pair((target_z*pi[...,None]).sum(axis=2)),
                pair(target_z.max(axis=2))]
        conditional = [scalar(pi[:-1]), scalar(mu[:-1]), scalar(target_pi[:-1]), z[:-1], target_z[:-1],
                       scalar(logsign(extra['q'][:-1])), scalar(logsign(extra['qv_adv'][:-1])),
                       scalar(extra['normalized_qv_adv'][:-1]),
                       np.eye(pi.shape[-1], dtype=np.float32)[a][...,None]]
        policy_emb = self.pool(np.concatenate(conditional, axis=-1), prefix+'sequential')
        base.extend((policy_emb.mean(axis=2), take(policy_emb, a)))
        return np.concatenate(base, axis=-1), policy_emb

    def forward(self, rollout, state):
        x, policy_emb = self.inputs(rollout, 'lstm/')
        hidden = self.weights['lstm/lstm/linear/b'].shape[0]//4
        h = np.zeros((x.shape[1],hidden), dtype=np.float32)
        c = np.zeros_like(h)
        reverse = []
        for t in range(len(x)-1,-1,-1):
            reset = rollout['is_terminal'][t,:,None]
            h, c = self.cell(x[t], (np.where(reset,0,h),np.where(reset,0,c)), 'lstm/lstm')
            reverse.append(h)
        x = np.stack(reverse[::-1])*self.linear(state[0], 'lstm/linear')
        action_x = np.broadcast_to(x[:,:,None,:], (*policy_emb.shape[:3],x.shape[-1]))
        action_x = np.concatenate((action_x,policy_emb),axis=-1)
        out = dict(meta_input_emb=self.linear(x, 'lstm/linear_1'), y=self.linear(x, 'lstm/linear_2'),
                   z=self.linear(x, 'lstm/linear_3'),
                   pi=self.linear(self.pool(action_x,'lstm/sequential_1',1),'lstm/linear_4')[...,0])
        prefix = 'lstm/~/meta_lstm/~unroll/'
        meta_x, _ = self.inputs(rollout,prefix)
        meta_x = np.concatenate((meta_x,out['meta_input_emb'],self.mlp(softmax(out['y']),prefix+'mlp')),axis=-1)
        meta_x = self.mlp(meta_x,prefix+'mlp_2',1).mean(axis=(0,1))
        return out, self.cell(meta_x,state,prefix+'lstm')
