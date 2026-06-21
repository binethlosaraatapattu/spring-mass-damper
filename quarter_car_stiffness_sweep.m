%% Quarter-Car Suspension Model - Body Stiffness Variation
% Single self-contained file (R2016b+), no Simulink / sim() required.
%
% Derived equations of motion:
%   Body:   m_B*ddz_B + d_B*dz_B + c_B*z_B = d_B*dz_W + c_B*z_W
%   Wheel:  m_W*ddz_W + (d_B+d_W)*dz_W + (c_B+c_W)*z_W
%                       = d_B*dz_B + c_B*z_B + d_W*dz_E + c_W*z_E
%   Road:   z_E(t) = A*sin(omega*t)
%   Output: F_dyn = m_B*ddz_B + m_W*ddz_W   (dynamic wheel force)

close all
clear all

%% Fixed parameters
m_B = 400;      % body (sprung) mass [kg]
d_B = 1500;     % suspension damping coefficient [Ns/m]
m_W = 40;       % wheel (unsprung) mass [kg]
c_W = 150000;   % tire spring constant [N/m]
d_W = 100;      % tire damping coefficient [Ns/m]
A   = 0.01;     % road input amplitude [m]

%% Sweep parameters
freq    = 0.1:0.1:50;            % frequency sweep [Hz]
c_B_vec = [10000 20000 30000];   % body (suspension) stiffness variation [N/m]

% Pre-allocate result arrays (one row per c_B value)
acc = zeros(3, length(freq));    % max body acceleration  [m/s^2]
F   = zeros(3, length(freq));    % max dynamic wheel force [N]

%% Simulation loop - integrate the ODEs for every c_B and every frequency
for h = 1:3
    c_B = c_B_vec(h);            % current body stiffness

    for i = 1:length(freq)
        f = freq(i);
        omega = 2*pi*f;          % excitation angular frequency [rad/s]

        tspan = [0 10];          % integration window [s]
        x0 = [0 0 0 0];          % zero initial conditions: [z_B dz_B z_W dz_W]

        % Numerically integrate the state-space ODEs with ode45
        [t, x] = ode45(@(t,x) qcar_eqns(t, x, m_B, c_B, d_B, m_W, c_W, d_W, A, omega), ...
                       tspan, x0);

        % Unpack state trajectories
        z_B  = x(:,1);  dz_B = x(:,2);
        z_W  = x(:,3);  dz_W = x(:,4);

        % Road input and its derivative at the solution time points
        z_E  = A*sin(omega*t);
        dz_E = A*omega*cos(omega*t);

        % Recover the accelerations from the equations of motion
        ddz_B = (c_B*(z_W - z_B) + d_B*(dz_W - dz_B)) / m_B;
        ddz_W = (c_B*(z_B - z_W) + d_B*(dz_B - dz_W) ...
                 - c_W*(z_W - z_E) - d_W*(dz_W - dz_E)) / m_W;

        % Dynamic wheel force (sum of inertial forces of both masses)
        F_dyn = m_B*ddz_B + m_W*ddz_W;

        % Use only the second half of the record (steady state)
        half = round(length(t)/2);
        acc(h,i) = max(abs(ddz_B(half:end)));
        F(h,i)   = max(abs(F_dyn(half:end)));
    end
end

%% Figure 1 - body acceleration vs frequency
figure(1)
loglog(freq, acc(1,:), freq, acc(2,:), freq, acc(3,:), 'LineWidth', 1.5)
xlabel('Frequency [Hz]')
ylabel('Body acceleration ddz_B [m/s^2]')
title('Variation of body stiffness - Body Acceleration')
legend('10000 N/m','20000 N/m','30000 N/m')
grid on

%% Figure 2 - dynamic wheel force vs frequency
figure(2)
loglog(freq, F(1,:), freq, F(2,:), freq, F(3,:), 'LineWidth', 1.5)
xlabel('Frequency [Hz]')
ylabel('Dynamic wheel force F_{dyn} [N]')
title('Variation of body stiffness - Dynamic Wheel Force')
legend('10000 N/m','20000 N/m','30000 N/m')
grid on

%% Local function - quarter-car equations of motion in state-space form
function dxdt = qcar_eqns(t, x, m_B, c_B, d_B, m_W, c_W, d_W, A, omega)
    % State vector:  x1 = z_B, x2 = dz_B, x3 = z_W, x4 = dz_W
    z_B  = x(1);  dz_B = x(2);
    z_W  = x(3);  dz_W = x(4);

    % Road excitation z_E and its velocity dz_E
    z_E  = A*sin(omega*t);
    dz_E = A*omega*cos(omega*t);

    % Accelerations from the equations of motion
    ddz_B = (c_B*(z_W - z_B) + d_B*(dz_W - dz_B)) / m_B;
    ddz_W = (c_B*(z_B - z_W) + d_B*(dz_B - dz_W) ...
             - c_W*(z_W - z_E) - d_W*(dz_W - dz_E)) / m_W;

    % State derivatives:  [dz_B; ddz_B; dz_W; ddz_W]
    dxdt = [dz_B; ddz_B; dz_W; ddz_W];
end
