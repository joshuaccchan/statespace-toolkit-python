function c = replay_case(seed, fn, in, nout, opts)
% the outputs of fn(in{:}, name-value options) on the replay stream of the seed
if nargin < 5, opts = struct(); end
nv = reshape([fieldnames(opts)'; struct2cell(opts)'], 1, []);
replay_start(seed);
cleanup = onCleanup(@() replay_stop());
out = cell(1, nout);
[out{:}] = fn(in{:}, nv{:});
c = pack_case(in, out);
c.opts = opts;
c.seed = seed;
c.count = replay_stop();
end
