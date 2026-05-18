import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Constants and Parameters
# ----------------------------

# Dust factor (assumed to be zero)
chi_d = 0

# Scaling factors
f_sc = 0.89  # Scaling factor
eta_sc = 0.28  # Cell efficiency

# Solar radiation intensity (W/m²)
I_s = 1359

# Maximum elevation angle (degrees and radians)
psi_max_deg = 1.5
psi_max = np.deg2rad(psi_max_deg)  # Convert to radians

# Duration of one lunar day (hours)
t_d = 708.33  # hours

# Number of days in one lunar year
d_nt = 365.25  # days

# Latitude (degrees)
# You can set this to your desired latitude
latitude_deg = 30.0  # Example: 30°
phi = np.deg2rad(latitude_deg)  # Convert to radians

# Inclination angle of the array (degrees and radians)
beta_deg = 30  # degrees
beta = np.deg2rad(beta_deg)  # radians

# ----------------------------
# Functions to Calculate ψ and α
# ----------------------------

def calculate_psi(dn):
    """
    Calculate the elevation angle ψ for a given day number dn.

    Parameters:
    dn (float or array-like): Day number(s) (1 to d_nt)

    Returns:
    float or array-like: Elevation angle ψ in radians
    """
    return psi_max * np.sin(2 * np.pi * dn / d_nt)


def calculate_alpha(phi, dn, ti):
    """
    Calculate the angle α for given latitude, day number, and time.

    Parameters:
    phi (float): Latitude in radians
    dn (float or array-like): Day number(s) (1 to d_nt)
    ti (float or array-like): Time within the lunar day in hours (0 to t_d)

    Returns:
    tuple:
        alpha (float or array-like): Angle α in radians
        theta_degrees (float or array-like): Angle θ in degrees
    """
    # Calculate Theta (θ)
    theta = np.arctan(np.tan(beta) * np.cos((2 * np.pi * ti / t_d) - np.pi))

    # Convert θ to degrees for better interpretation
    theta_degrees = np.degrees(theta)

    # Optional: Print the results
    # print(f"Theta (in radians): {theta}")
    # print(f"Theta (in degrees): {theta_degrees}")

    # Calculate ψ using equation (2.3)
    psi = calculate_psi(dn)

    # Calculate the argument inside the arccos in equation (2.2)
    argument = np.sin(phi) * np.sin(psi) - np.cos(phi) * np.cos(psi) * np.cos(2 * np.pi * ti / t_d)

    # Ensure the argument is within the valid range for arccos [-1, 1]
    argument = np.clip(argument, -1.0, 1.0)

    # Calculate α using equation (2.2)
    alpha = (np.pi / 2) - np.arccos(argument)

    return alpha, theta_degrees


def calculate_PPV(alpha, theta_deg, A_a):
    """
    Calculate the PV power generation P_PV(t) using equation (2.1).

    Parameters:
    alpha (float or array-like): Angle α in radians
    theta_deg (float or array-like): Angle θ in degrees
    A_a (float): Area of the PV array in m²

    Returns:
    float or array-like: Power generated P_PV(t) in Watts
    """
    theta_rad = np.deg2rad(theta_deg)  # Convert θ from degrees to radians
    PPV_t = (1 - chi_d) * f_sc * eta_sc * A_a * I_s * np.sin(alpha + theta_rad)
    return PPV_t


# ----------------------------
# Example Usage
# ----------------------------

if __name__ == "__main__":
    # Example Parameters
    A_a = 1.0  # Area of PV array in m² (set as needed)

    # Example: Calculate α for a specific day and time
    dn_example = 100       # Day number (e.g., 100th day of the lunar year)
    ti_example = 354.165   # Time in hours (e.g., half of t_d)

    # Calculate α and θ for the example
    alpha_example, theta_deg_example = calculate_alpha(phi, dn_example, ti_example)

    # Convert α to degrees for readability
    alpha_deg = np.rad2deg(alpha_example)

    print(f"Calculated α for latitude {latitude_deg}°, day {dn_example}, time {ti_example}h:")
    print(f"α = {alpha_deg:.2f} degrees")
    print(f"Theta = {theta_deg_example:.2f} degrees")

    # ----------------------------
    # Optional: Plot α and P_PV(t) over a Lunar Day
    # ----------------------------

    # Define a range of time points within one lunar day
    ti_range = np.linspace(0, t_d, 1000)  # 0 to t_d hours

    # Choose a specific day, e.g., dn = 100
    dn_specific = dn_example

    # Calculate alpha and theta for all time points
    alpha_values, theta_deg_values = calculate_alpha(phi, dn_specific, ti_range)

    # Convert alpha to degrees
    alpha_deg_values = np.rad2deg(alpha_values)

    # Calculate P_PV(t) assuming A_a = 1 m²
    PPV_values = calculate_PPV(alpha_values, theta_deg_values, A_a)

    # Plotting α and P_PV(t) vs. Time
    plt.figure(figsize=(12, 8))

    # Plot α
    plt.subplot(2, 1, 1)
    plt.plot(ti_range, alpha_deg_values, label=r'$\alpha$ (degrees)', color='blue')
    plt.title(f'Angle α over Time on Day {dn_specific} at Latitude {latitude_deg}°')
    plt.xlabel('Time (hours)')
    plt.ylabel(r'$\alpha$ (degrees)')
    plt.grid(True)
    plt.legend()

    # Plot P_PV(t)
    plt.subplot(2, 1, 2)
    plt.plot(ti_range, PPV_values, color='orange', label=r'$P_{PV}(t)$ (W)')
    plt.title(f'PV Power Generation over Time on Day {dn_specific} at Latitude {latitude_deg}°')
    plt.xlabel('Time (hours)')
    plt.ylabel(r'$P_{PV}(t)$ (W)')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.show()
