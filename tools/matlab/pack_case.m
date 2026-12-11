function c = pack_case(in, out)
% one field per input and output, in1, in2, ... and out1, out2, ..., which loadmat
% reads back without the ambiguities of a cell array
c.nin = numel(in);
c.nout = numel(out);
for i = 1:numel(in), c.(sprintf('in%d', i)) = in{i}; end
for i = 1:numel(out), c.(sprintf('out%d', i)) = out{i}; end
end
