function fx = cases_midas_nowcast(matlab_repo)
% cases_midas_nowcast - the cases of the helpers of tutorials/midas_nowcast, run from a copy of
% its private folder on the data of the MATLAB toolkit: nfci_release on the Fridays of the unit
% test and on every date of the NFCI; nowcast_rows at the three origins, with the quarters,
% counts and dates of every row and the other values of some rows; latest_origin with the
% predictors cut at several dates; ar_nowcast; and the nowcast and scores of one_job of
% build.m, copied below as one_run, for four models. Dates are days since 1 January 1970.

tmp = tempname; mkdir(tmp);
copyfile(fullfile(matlab_repo, 'tutorials', 'midas_nowcast', 'private', '*.m'), tmp);
addpath(tmp);
cleanup = onCleanup(@() remove(tmp));
t0 = datetime(1970, 1, 1);
d = fullfile(matlab_repo, 'examples', 'data');

    % the release days of the NFCI
fri = datetime([2017 6 2; 2017 5 26; 2021 7 2; 2026 10 9; 2019 12 27; 2000 1 14; 2018 12 21; ...
    2018 11 16]);
nf = readtable(fullfile(d, 'NFCI_weekly.csv'));
rel = @(x) days(nfci_release(t0 + caldays(x)) - t0);
fx.nfci_release = {run_case(rel, {days(fri - t0)}, 1), ...
    run_case(rel, {days(nf.observation_date - t0)}, 1)};

    % the rows at the three origins
R = {nowcast_rows(matlab_repo, 1), nowcast_rows(matlab_repo, 2), nowcast_rows(matlab_repo, 3)};
T = numel(R{1}.q);
idx = unique([1:3, round(linspace(1, T, 16)), find(R{1}.q == 2000), find(R{1}.q == 2008.75), ...
    T-2:T]);
rows = @(j, idx) rows_case(matlab_repo, j, idx);
fx.nowcast_rows = {run_case(rows, {1, idx}, 11), run_case(rows, {2, idx}, 11), ...
    run_case(rows, {3, idx}, 11)};

    % the latest origin: the data as they stand; no monthly value for the quarter; the NFCI,
    % the spread or the monthly predictor cut short; and an NFCI value whose release moves to
    % Thursday, 22 February 2018, after Washington's Birthday, which completes February
ends = days(datetime([2025 11 1; 2026 9 25; 2026 10 2]) - t0)';
lat = @(qn, mlast, hcut) latest_case(matlab_repo, qn, mlast, hcut);
c = {[2025 1 1], ends(1), ends(2:3); [2025 10 1], ends(1), ends(2:3); ...
    [2026 1 1], ends(1), ends(2:3); ...
    [2025 10 1], ends(1), [days(datetime(2025, 12, 12) - t0) ends(3)]; ...
    [2025 7 1], ends(1), [ends(2) days(datetime(2025, 8, 20) - t0)]; ...
    [2018 1 1], ends(1), days(datetime([2018 2 16; 2018 3 30]) - t0)'; ...
    [2018 1 1], days(datetime(2017, 12, 1) - t0), days(datetime([2018 2 16; 2018 3 30]) - t0)'};
fx.latest_origin = cell(1, size(c, 1));
for i = 1:size(c, 1)
    fx.latest_origin{i} = run_case(lat, {days(datetime(c{i, 1}) - t0), c{i, 2}, c{i, 3}}, 1);
end

    % the AR(2) benchmark and the nowcasts of build.m, for the target 1990Q1
iq = find(R{1}.q == 1990);
o = 1:iq-1;
fx.ar_nowcast = {replay_case(401, @ar_mv, {R{1}.y(o), [ones(numel(o), 1) R{1}.X0(o, 2) ...
    R{1}.y2(o)], [1 R{1}.X0(iq, 2) R{1}.y2(iq)], 4, 3}, 2)};
mt = median(R{3}.m, 1);
pc = struct('xi2', [10 .001*mt(1)^2; 10 .001*mt(2)^2]);
run1 = @(k, j, iq, b) one_run(R, pc, k, j, iq, b, 3, 2);
fx.one_run = {replay_case(411, run1, {1, 1, iq, 1}, 1), ...
    replay_case(412, run1, {3, 2, iq, 1}, 1), ...
    replay_case(413, run1, {5, 3, iq, 1}, 1), replay_case(414, run1, {4, 3, iq, 2}, 1)};
end

function [q, m, iplast, hlast, y, y2, X0, W1, W2, A1, A2] = rows_case(matlab_repo, j, idx)
% nowcast_rows at the end of month j: the quarter labels, counts and dates of every row, and
% the other values of the rows idx
R = nowcast_rows(matlab_repo, j);
t0 = datetime(1970, 1, 1);
q = R.q; m = R.m; iplast = days(R.iplast - t0); hlast = days(R.hlast - t0);
y = R.y(idx); y2 = R.y2(idx); X0 = R.X0(idx, :);
W1 = R.W{1}(idx, :); W2 = R.W{2}(idx, :); A1 = R.A{1}(idx, :); A2 = R.A{2}(idx, :);
end

function j = latest_case(matlab_repo, qn, mlast, hcut)
% latest_origin for the quarter that starts on day qn, on the data with the monthly predictor
% cut at the month mlast and the NFCI and the spread at the dates hcut, NaN if none
t0 = datetime(1970, 1, 1);
d = fullfile(matlab_repo, 'examples', 'data');
md = readtable(fullfile(d, 'FRED-MD.csv'), 'VariableNamingRule', 'preserve');
ipd = datetime(floor(md.Date), round(12*(md.Date - floor(md.Date))) + 1, 1) - calmonths(1);
nf = readtable(fullfile(d, 'NFCI_weekly.csv'));
sp = readtable(fullfile(d, 'T10Y3M_daily.csv'));
sp = sp(~isnan(sp.T10Y3M), :);
nd = nf.observation_date(nf.observation_date <= t0 + caldays(hcut(1)));
sd = sp.observation_date(sp.observation_date <= t0 + caldays(hcut(2)));
hf = {struct('d', nd, 'r', nfci_release(nd)), struct('d', sd)};
j = latest_origin(t0 + caldays(qn), ipd(ipd <= t0 + caldays(mlast)), 1, hf);
end

function [m, v] = ar_mv(y, X, xT, nsim, burnin)
% ar_nowcast, its predictive means and variances
f = ar_nowcast(y, X, xT, nsim, burnin);
m = f.m; v = f.v;
end

function r = one_run(R, pc, k, j, iq, b, nsim, burnin)
% the computation of one_job of build.m for model k, horizon j, row iq and prior b, without
% its file and its seed; the seconds are 0
models = struct('tvb', {false, false, false, true, true, false}, ...
    'tvtheta', {false, false, false, true, false, true}, ...
    'sv', {false, false, true, true, true, true});
rr = R{j};
if b == 1, pr = struct(); else, pr = pc; end
o = 1:iq-1;
X0 = rr.X0(1:iq,:); W = {rr.W{1}(1:iq,:), rr.W{2}(1:iq,:)}; A = {rr.A{1}(1:iq,:), rr.A{2}(1:iq,:)};
if k == 1
    f = ar_nowcast(rr.y(o), [ones(numel(o),1) rr.X0(o,2) rr.y2(o)], ...
        [1 rr.X0(iq,2) rr.y2(iq)], nsim, burnin);
    f.res = 0; f.acc = zeros(2,5); f.th = zeros(2,5); f.xi2 = zeros(2,5);
else
    fr = ssm.models.tvp_midas(rr.y(o), X0, W, A, 'tvb', models(k).tvb, 'tvtheta', ...
        models(k).tvtheta, 'sv', models(k).sv, 'nsim', nsim, 'burnin', burnin, 'prior', pr);
    f = struct('m', fr.nowcast.m, 'v', fr.nowcast.v, 'res', fr.max_resid, 'acc', fr.acc, ...
        'th', [mean(fr.nowcast.theta{1}, 1); mean(fr.nowcast.theta{2}, 1)], 'xi2', fr.xi2_mean);
end
y = rr.y(iq);
l = -.5*log(2*pi*f.v) - .5*(y - f.m).^2./f.v;
q = arrayfun(@(p) mixquantile(p, f.m, f.v), [.05 .1 .5 .95]);
r = [mean(f.m), max(l) + log(mean(exp(l - max(l)))), q, f.res, 0, ...
    reshape(f.acc', 1, []), reshape(f.th', 1, []), reshape(f.xi2', 1, [])];
end

function x = mixquantile(p, m, v)
% the p-quantile of the equally weighted mixture of N(m_i, v_i), as in build.m
s = sqrt(v);
x = fzero(@(q) mean(normcdf((q - m)./s)) - p, [min(m - 8*s) max(m + 8*s)]);
end

function remove(tmp)
% take the copies off the path and delete them
rmpath(tmp);
rmdir(tmp, 's');
end
