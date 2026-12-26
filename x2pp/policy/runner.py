"""Run an ONNX policy. PPO predicts one action per step (chunk = 1); longer chunks are averaged where they overlap."""
import numpy as np

from x2pp.env.sim import ACT_DIM


class PolicyRunner:
    def __init__(self, fn, norm, chunk, decay=0.05, ensemble=True):
        self.fn, self.n, self.k, self.decay, self.ensemble = fn, norm, chunk, decay, ensemble
        self.reset()

    @classmethod
    def load(cls, path, **kw):
        path = str(path)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        z = np.load(path.replace(".onnx", "_norm.npz"))
        return cls(lambda x: s.run(None, {"obs": x})[0], dict(z), int(z["chunk"]), **kw)

    def reset(self):
        self.chunks, self.t = [], 0

    def act(self, obs):
        x = np.clip((obs - self.n["obs_mean"]) / self.n["obs_std"], -8, 8).astype(np.float32)[None]
        c = self.fn(x)[0] * self.n["act_std"] + self.n["act_mean"]
        if not self.ensemble:       # open-loop execution of 8 steps of each chunk
            if self.t % 8 == 0:
                self.chunks = [c]
            self.t += 1
            return self.chunks[0][(self.t - 1) % 8].astype(float)
        self.chunks = [(a, b) for a, b in self.chunks if self.t - a < self.k] + [(self.t, c)]
        w = np.array([np.exp(-self.decay * (self.t - a)) for a, _ in self.chunks])      # newer chunks weigh more
        out = sum(wi * b[self.t - a] for wi, (a, b) in zip(w, self.chunks)) / w.sum()
        self.t += 1
        return np.asarray(out, float).reshape(ACT_DIM)
