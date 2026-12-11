function c = run_case(fn, in, nout, opts)
% the outputs of fn(in{:}, name-value options), with the built-in random numbers
if nargin < 4, opts = struct(); end
nv = reshape([fieldnames(opts)'; struct2cell(opts)'], 1, []);
out = cell(1, nout);
[out{:}] = fn(in{:}, nv{:});
c = pack_case(in, out);
c.opts = opts;
end
