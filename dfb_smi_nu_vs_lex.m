function out = dfb_smi_nu_vs_lex()
% Run:
%   out = dfb_smi_nu_vs_lex;
%
% Compute the lasing frequency detuning versus external cavity length for a
% distributed feedback (DFB) laser subject to self-mixing. The routine
% tracks the resonance condition by minimizing the T11 element of the
% assembled transfer matrix, renders the detuning curve, and returns the
% sampled frequency data.

    % ----- Simulation setup -----
    [c0, ~] = physconst_();

    params = struct();
    params.lambda0   = 1550e-9;     % Bragg wavelength (m)
    params.n_hi      = 3.45;        % High-index layer refractive index
    params.d_hi      = 115e-9;      % High-index layer thickness (m)
    params.n_lo      = 3.2;         % Low-index layer refractive index
    params.d_lo      = 118e-9;      % Low-index layer thickness (m)
    params.N         = 400;         % Number of grating periods (even)
    params.neff      = 3.3;         % Effective index in the phase shift region
    params.n_left    = 1.0;         % Ambient index at the chip front facet
    params.n_chip    = 3.3;         % Effective index of the chip waveguide
    params.n_ex      = 1.45;        % External cavity refractive index (e.g., fiber)
    params.rt_mag    = 0.3;         % Target reflector magnitude
    params.rt_phase  = pi/4;        % Target reflector phase (rad)

    % External cavity sampling (meters)
    L_min  = 50e-6;
    L_max  = 600e-6;
    n_L    = 61;
    L_list = linspace(L_min, L_max, n_L).';

    % Initialize frequency tracking near the Bragg resonance
    wB     = 2*pi*c0/params.lambda0;
    w_last = wB;

    nu_list = zeros(size(L_list));

    opts = optimset('Display', 'off', 'TolX', 1e-8);

    for idx = 1:numel(L_list)
        L_ex = L_list(idx);
        cost_fun = @(w) T11_cost_(w, L_ex, params);

        [w_opt, fval, exitflag] = fminsearch(cost_fun, w_last, opts);
        if exitflag <= 0
            [w_opt, fval, exitflag] = fminsearch(cost_fun, wB, opts);
        end
        if exitflag <= 0
            error('dfb_smi_nu_vs_lex:rootFindingFailed', ...
                'Failed to locate resonance at L = %.3f um (fval=%g).', L_ex*1e6, fval);
        end

        nu_list(idx) = w_opt/(2*pi);
        w_last = w_opt;
    end

    % ----- Post-processing and visualization -----
    nu_mean = mean(nu_list);
    delta_nu_MHz = (nu_list - nu_mean)/1e6;

    figure('Name', 'DFB SMI Frequency Detuning', 'Color', 'w');
    plot(L_list*1e6, delta_nu_MHz, 'o-', 'LineWidth', 1.25, 'MarkerSize', 6);
    xlabel('External cavity length L_{ex} (\mum)');
    ylabel('Frequency detuning \Delta\nu (MHz)');
    title('DFB self-mixing: \Delta\nu vs. L_{ex}');
    grid on;
    box on;

    out = struct('L_list', L_list, 'nu_list', nu_list);
end

function [c0, mu0] = physconst_()
    c0  = 299792458.0;      % m/s
    mu0 = 4*pi*1e-7;        % H/m
end

function c0 = physconst_c0_()
    c0  = 299792458.0;
end

function T = T_if_(n1, n2)
    [c0, mu0] = physconst_();
    Y1 = n1/(mu0*c0);
    Y2 = n2/(mu0*c0);
    M1 = [1, 1;  Y1, -Y1];
    M2 = [1, 1;  Y2, -Y2];
    T  = (M2 \ M1);
end

function P = P_layer_(n, d, w)
    c0 = physconst_c0_();
    k  = (w/c0)*n;
    P  = diag([exp(-1i*k*d), exp(+1i*k*d)]);
end

function U = U_period_(w, n_hi, d_hi, n_lo, d_lo)
    Ph  = P_layer_(n_hi, d_hi, w);
    Thl = T_if_(n_hi, n_lo);
    Pl  = P_layer_(n_lo, d_lo, w);
    Tlh = T_if_(n_lo, n_hi);
    U   = Tlh * Pl * Thl * Ph;
end

function Pphi = P_phaseShift_lambda4_(w, lambda0, neff)
    d_equiv = lambda0/(4*neff);
    Pphi = P_layer_(neff, d_equiv, w);
end

function T = T_left_facet_(n_left, n_chip)
    T = T_if_(n_left, n_chip);
end

function T = T_chip_to_ex_(n_chip, n_ex)
    T = T_if_(n_chip, n_ex);
end

function P = P_external_(w, n_ex, L_ex)
    P = P_layer_(n_ex, L_ex, w);
end

function Tex = T_ex_to_target_(n_ex, rt_mag, rt_phase)
    r   = rt_mag .* exp(1i*rt_phase);
    n_t = n_ex * (1 + r) / (1 - r);
    Tex = T_if_(n_ex, n_t);
end

function A_pow = MatrixPower_(A, m)
    if m < 0 || abs(round(m)-m) > 0
        error('MatrixPower_: m must be a non-negative integer.');
    end
    A_pow = eye(2);
    base = A;
    mm = round(m);
    while mm > 0
        if bitand(mm,1)
            A_pow = base * A_pow;
        end
        base = base * base;
        mm = floor(mm/2);
    end
end

function Ttot = T_total_(w, L_ex, p)
    U1     = U_period_(w, p.n_hi, p.d_hi, p.n_lo, p.d_lo);
    U_half = MatrixPower_(U1, round(p.N/2));
    Pphi   = P_phaseShift_lambda4_(w, p.lambda0, p.neff);
    Tdfb   = U_half * Pphi * U_half;

    T01  = T_left_facet_(p.n_left, p.n_chip);
    TNex = T_chip_to_ex_(p.n_chip, p.n_ex);
    Pex  = P_external_(w, p.n_ex, L_ex);
    Tex  = T_ex_to_target_(p.n_ex, p.rt_mag, p.rt_phase);

    Ttot = Tex * Pex * TNex * Tdfb * T01;
end

function val = T11_cost_(w, L_ex, p)
    T = T_total_(w, L_ex, p);
    val = abs(T(1,1))^2;
end