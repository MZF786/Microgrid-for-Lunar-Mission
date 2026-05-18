import numpy as np
import pandas as pd
from scipy.optimize import minimize
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ----------------------------
# Constants and Parameters
# ----------------------------

# Financial and Cost Parameters
r = 0.06       # Discount rate (6%)
l = 5          # Optimization period in years (1 or 5)
FC = 600       # Fixed Cost ($/kWh)
MC = 20        # Maintenance Cost ($/kWh)

# Battery Parameters
Bdod = 0.80            # Battery Depth of Discharge (80%)
Sb = 200               # Specific Battery Energy (Wh/kg)
eta_c = 0.80           # Charging Efficiency
eta_d = 0.80           # Discharging Efficiency
B_max = 1.0            # Maximum scaling factor for Ecap (dimensionless)
delta = 0.05           # Flexibility parameter for final energy (5%)

# PV Array Parameters
sigma_s = 0.55         # Specific PV Mass (kg/m²)

# Battery Degradation Parameters
k_lambda1 = 1.40e5
k_lambda2 = -5.01e-1
k_lambda3 = -1.23e5
k_rho = 1.04
rho_ref = 0.5
k_T = 6.93e-2          # Given
k_tt = 4.14e-10        # Assuming t is in seconds
T_ref = 25             # Reference Temperature (°C)

# Total Battery Cycles Calculation
def calculate_Btotcycles(Bdod):
    return -0.0799 * Bdod**3 + 20.035 * Bdod**2 - 1757.6 * Bdod + 57778

Btotcycles = calculate_Btotcycles(Bdod)

# Define the minimum energy requirement (kWh) - Adjust as per mission requirements
E_min_requirement = 100  # Example: 100 kWh

# ----------------------------
# Objective Function Components
# ----------------------------

def calculate_AOTC(r, l, FC, Ecap):
    """
    Calculate the Annualized One-Time Cost (AOTC) of the battery.
    """
    numerator = r * (1 + r)**l
    denominator = (1 + r)**l - 1
    AOTC = (numerator / denominator) * FC * Ecap
    return AOTC

def calculate_TCPD(r, l, Ecap, MC):
    """
    Calculate the Total Cost Per Day (TCPD).
    """
    AOTC = calculate_AOTC(r, l, FC, Ecap)
    TCPD = (AOTC + Ecap * MC) / 365
    return TCPD

def calculate_MB(Ecap, Sb, Bdod):
    """
    Calculate the Mass of the Battery (MB).
    """
    Ecap_Wh = Ecap * 1000  # Convert kWh to Wh
    MB = Ecap_Wh / (Sb * Bdod)
    return MB

def calculate_MPV(Aa, sigma_s):
    """
    Calculate the Mass of the PV Array (MPV).
    """
    MPV = sigma_s * Aa
    return MPV

def calculate_J(Ecap, Aa, r, l, MC, FC, Bdod, Sb, sigma_s):
    """
    Calculate the objective function J(Ecap, Aa).
    """
    TCPD = calculate_TCPD(r, l, Ecap, MC)
    MB = calculate_MB(Ecap, Sb, Bdod)
    MPV = calculate_MPV(Aa, sigma_s)
    J = TCPD + MB + MPV
    return J

# ----------------------------
# Battery Degradation Functions
# ----------------------------

def S_lambda(lambda_):
    """
    Load Condition Function S_lambda(lambda).
    """
    denominator = (k_lambda1 * (lambda_)**k_lambda2) + k_lambda3
    if denominator == 0:
        raise ZeroDivisionError("Denominator in S_lambda(lambda) computation is zero.")
    return 1 / denominator

def S_rho(rho):
    """
    State of Charge Function S_rho(rho).
    """
    return np.exp(k_rho * (rho - rho_ref))

def S_T(T):
    """
    Corrected Temperature Function S_T(T).
    As per user: S_T(T) = e^{((kT) * (T − Tref)) * (Tref / T)}
    """
    if T <= 0:
        raise ValueError("Temperature T must be greater than 0°C to avoid division by zero.")
    exponent = k_T * (T - T_ref) * (T_ref / T)
    return np.exp(exponent)

def S_t(t):
    """
    Time Function S_t(t).
    """
    return k_tt * t

def f_cyc(rho, lambda_, T):
    """
    Cyclic Aging Function f_cyc.
    """
    return S_lambda(lambda_) * S_rho(rho) * S_T(T)

def f_cal(t, rho, T):
    """
    Calendar Aging Function f_cal.
    """
    return S_t(t) * S_rho(rho) * S_T(T)

def calculate_degradation(Ecap):
    """
    Calculate total degradation f_d based on cyclic and calendar aging.
    Simplified for this implementation.
    """
    # Average operational parameters
    rho_avg = 0.5      # Average SoC (example value)
    lambda_avg = 1.0   # Average load condition parameter (dimensionless)
    T_oper = 22        # Operating temperature in °C
    t_oper = l * 365 * 24 * 3600    # Total operating time in seconds (assuming hourly steps)

    # Calculate cyclic aging
    # Estimate number of cycles based on energy requirements
    daily_cycles = E_min_requirement / (Bdod * Ecap)  # Number of full cycles per day
    total_cycles = daily_cycles * 365 * l
    L_cyc = total_cycles * f_cyc(rho_avg, lambda_avg, T_oper)

    # Calculate calendar aging
    L_cal = f_cal(t_oper, rho_avg, T_oper)

    # Total degradation
    f_d = L_cyc + L_cal
    return f_d

# ----------------------------
# Constraints
# ----------------------------

def energy_balance_constraint(x):
    """
    Constraint to ensure that the battery capacity meets the minimum energy requirement.
    """
    Ecap = x[0]
    return Ecap - E_min_requirement  # Must be >= 0

def battery_cycle_constraint(x):
    """
    Constraint to ensure Bcycles < Btotcycles.
    """
    Ecap, Aa = x
    # Simplified estimation of cycles
    daily_cycles = E_min_requirement / (Bdod * Ecap)  # Number of full cycles per day
    total_cycles = daily_cycles * 365 * l
    return Btotcycles - total_cycles  # Must be >= 0

def charging_power_constraint(x):
    """
    Constraint to ensure 0 <= Pc_t <= Pc_t_max
    Simplified as Pc_t_max = k_charge * Aa
    Assume average charging power needed per day
    """
    Ecap, Aa = x
    k_charge = 50  # W/m²
    Pc_max = (k_charge * Aa) / 1000  # Convert W to kW
    charging_energy_per_day = E_min_requirement / eta_c  # kWh / dimensionless
    Delta_t = 24  # hours
    average_Pc = charging_energy_per_day / Delta_t  # kWh/h = kW
    return Pc_max - average_Pc  # Must be >=0

def discharging_power_constraint(x):
    """
    Constraint to ensure 0 <= Pd_t <= Pd_t_max
    Simplified as Pd_t_max = k_discharge * Ecap
    Assume average discharging power needed per day
    """
    Ecap, Aa = x
    Pd_max = 0.2 * Ecap  # k_discharge = 0.2 kW/kWh
    # Total discharging energy per day = E_min_requirement / eta_d
    discharging_energy_per_day = E_min_requirement / eta_d
    # Average discharging power per day (assuming discharging over Delta_t hours)
    Delta_t = 24  # Discharging period in hours (assuming full day)
    average_Pd = discharging_energy_per_day / Delta_t
    return Pd_max - average_Pd  # Must be >=0

def final_energy_constraint(x):
    """
    Constraint to ensure that the final energy E(T) is within (1 ± delta) * E(0).
    """
    Ecap = x[0]
    f_d = calculate_degradation(Ecap)
    Ecap_new = (1 - f_d) * Ecap
    # Ensure Ecap_new >= E_min_requirement
    return Ecap_new - E_min_requirement  # Must be >=0

# ----------------------------
# Optimization Setup
# ----------------------------

# Initial guesses for Ecap (kWh) and Aa (m²)
initial_guess = [E_min_requirement, 10]  # Example: [100 kWh, 10 m²]

# Bounds for Ecap and Aa to ensure they are positive and within realistic limits
bounds = [
    (E_min_requirement, 1000),  # Ecap between E_min_requirement and 1000 kWh
    (0.1, 1000)                  # Aa between 0.1 and 1000 m²
]

# Define constraints in the format required by scipy.optimize
constraints = [
    {
        'type': 'ineq',
        'fun': energy_balance_constraint
    },
    {
        'type': 'ineq',
        'fun': battery_cycle_constraint
    },
    {
        'type': 'ineq',
        'fun': charging_power_constraint
    },
    {
        'type': 'ineq',
        'fun': discharging_power_constraint
    },
    {
        'type': 'ineq',
        'fun': final_energy_constraint
    }
]

# Define the objective function for the optimizer
def objective(x):
    Ecap, Aa = x
    # Apply degradation
    try:
        f_d = calculate_degradation(Ecap)
    except Exception as e:
        # Penalize invalid degradation calculations
        return np.inf
    Ecap_new = (1 - f_d) * Ecap
    # Ensure Ecap_new is positive
    if Ecap_new <= 0:
        return np.inf
    # Update J with degraded Ecap
    return calculate_J(Ecap_new, Aa, r, l, MC, FC, Bdod, Sb, sigma_s)

# ----------------------------
# Perform the Optimization
# ----------------------------

result = minimize(
    objective,
    initial_guess,
    method='SLSQP',
    bounds=bounds,
    constraints=constraints,
    options={'disp': True}
)

# ----------------------------
# Extract and Display Results
# ----------------------------

if result.success:
    optimal_Ecap, optimal_Aa = result.x
    try:
        f_d = calculate_degradation(optimal_Ecap)
        Ecap_new = (1 - f_d) * optimal_Ecap
        optimal_J = calculate_J(Ecap_new, optimal_Aa, r, l, MC, FC, Bdod, Sb, sigma_s)
        print("\nOptimization Successful!")
        print(f"Optimal Battery Capacity (Ecap): {optimal_Ecap:.2f} kWh")
        print(f"Optimal PV Array Area (Aa): {optimal_Aa:.2f} m²")
        print(f"Minimum Objective Function Value (J): {optimal_J:.2f}")
    except Exception as e:
        print("\nError in calculating degradation or objective function:", e)
else:
    print("\nOptimization Failed!")
    print(result.message)

# ----------------------------
# Save Results to Excel
# ----------------------------

if result.success:
    # Create a DataFrame to store the results
    data = {
        'Parameter': [
            'Optimal Battery Capacity (kWh)',
            'Optimal PV Array Area (m²)',
            'Minimum Objective Function Value (J)'
        ],
        'Value': [
            round(optimal_Ecap, 2),
            round(optimal_Aa, 2),
            round(optimal_J, 2)
        ]
    }

    df_results = pd.DataFrame(data)

    # Define the Excel file name
    excel_file = 'optimization_results_with_battery_constraints_corrected.xlsx'

    # Save the DataFrame to an Excel file
    df_results.to_excel(excel_file, index=False)

    print(f"\nResults have been saved to '{excel_file}'.")