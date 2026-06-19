%% Quarter-Car Suspension Model
% Derived equations (no Simulink required):
%
% Body:   m_B*ddz_B + d_B*dz_B + c_B*z_B = d_B*dz_W + c_B*z_W
% Wheel:  m_W*ddz_W + (d_B+d_W)*dz_W + (c_B+c_W)*z_W = d_B*dz_B + c_B*z_B + d_W*dz_E + c_W*z_E
%
% Output: F_dyn = m_B*ddz_B + m_W*ddz_W

close all
clear all

%% Parameters
m_B = 400;      % body (sprung) mass [kg]
c_B = 20000;    % suspension spring constant [N/m]
d_B = 1500;     % suspension damping coefficient [Ns/m]

c_W = 150000;   % tire spring constant [N/m]
d_W = 100;      % tire damping coefficient [Ns/m]

A = 0.01;       % road input amplitude [m]

freq = 0.1:0.1:50;        % frequency sweep [Hz]
wheelmass = [30 40 50];   % variation of wheel mass [kg]

acc = zeros(3, length(freq));
F   = zeros(3, length(freq));

%% Simulation loop
for h = 1:3
    m_W = wheelmass(h);
    for i = 1:length(freq)
        f = freq(i);
        omega = 2*pi*f;

        tspan = [0 10];
        x0 = [0 0 0 0];   % [z_B, dz_B, z_W, dz_W]

        [t, x] = ode45(@(t,x) qcar_eqns(t, x, m_B, c_B, d_B, m_W, c_W, d_W, A, omega), tspan, x0);

        z_B  = x(:,1);  dz_B = x(:,2);
        z_W  = x(:,3);  dz_W = x(:,4);

        z_E  = A*sin(omega*t);
        dz_E = A*omega*cos(omega*t);

        ddz_B = (c_B*(z_W - z_B) + d_B*(dz_W - dz_B)) / m_B;
        ddz_W = (c_B*(z_B - z_W) + d_B*(dz_B - dz_W) - c_W*(z_W - z_E) - d_W*(dz_W - dz_E)) / m_W;

        F_dyn = m_B*ddz_B + m_W*ddz_W;

        half = round(length(t)/2);
        acc(h,i) = max(abs(ddz_B(half:end)));
        F(h,i)   = max(abs(F_dyn(half:end)));
    end
end

%% Plot results
figure(1)
loglog(freq, acc(1,:), freq, acc(2,:), freq, acc(3,:), 'LineWidth', 1.5)
xlabel('Frequency [Hz]')
ylabel('Body acceleration ddz_B [m/s^2]')
title('Variation of wheel mass - Body Acceleration')
legend('30 kg','40 kg','50 kg')
grid on

figure(2)
loglog(freq, F(1,:), freq, F(2,:), freq, F(3,:), 'LineWidth', 1.5)
xlabel('Frequency [Hz]')
ylabel('Dynamic wheel force F_{dyn} [N]')
title('Variation of wheel mass - Dynamic Wheel Force')
legend('30 kg','40 kg','50 kg')
grid on

%% Local function - quarter car equations of motion (state space form)
function dxdt = qcar_eqns(t, x, m_B, c_B, d_B, m_W, c_W, d_W, A, omega)
    z_B  = x(1);  dz_B = x(2);
    z_W  = x(3);  dz_W = x(4);

    z_E  = A*sin(omega*t);
    dz_E = A*omega*cos(omega*t);

    ddz_B = (c_B*(z_W - z_B) + d_B*(dz_W - dz_B)) / m_B;
    ddz_W = (c_B*(z_B - z_W) + d_B*(dz_B - dz_W) - c_W*(z_W - z_E) - d_W*(dz_W - dz_E)) / m_W;

    dxdt = [dz_B; ddz_B; dz_W; ddz_W];
end
