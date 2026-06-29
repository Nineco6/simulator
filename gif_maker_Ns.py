import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import io
import warnings
import os
from concurrent.futures import ProcessPoolExecutor

# Import the modified physics engine
from Engine.nescafe import compute_shape_rcs_fields

# Ignore plotting warnings for clean execution
warnings.filterwarnings('ignore')

def render_single_frame(args):
    """
    Worker function to compute and render a single frame independently.
    Accepts a tuple of arguments to be compatible with executor.map.
    """
    i, Ns_val, num_frames = args
    
    # Matching the dimensions from the provided sample image
    a_val = 1.0
    b_val = 1.0 
    
    print(f"Rendering frame {i+1}/{num_frames} (Ns = {Ns_val}) on PID {os.getpid()}...")
    
    # 1. Compute Physics (Passing Ns_val to the updated engine)
    # p3 is phase_offset, passing 0 for an upright ellipse
    phi, acs_m, acs_p, X, Y, u_m, u_p, gx, gy = compute_shape_rcs_fields(
        'ellipse', a_val, b_val, 0, Ns=Ns_val
    )
    
    # 2. Render Figure
    fig = plt.figure(figsize=(18, 6))
    
    # --- Subplot 1: Total Field MoM ---
    ax1 = fig.add_subplot(1, 3, 1)
    c1 = ax1.pcolormesh(X, Y, u_m, cmap='jet', shading='auto', vmin=-2, vmax=2)
    ax1.plot(gx, gy, 'k-', linewidth=2)
    ax1.set_title(f'MoM Near-Field (Total Real)\n$N_s$ = {Ns_val}', fontsize=12)
    ax1.set_aspect('equal')
    fig.colorbar(c1, ax=ax1)
    
    # --- Subplot 2: Total Field PO ---
    ax2 = fig.add_subplot(1, 3, 2)
    c2 = ax2.pcolormesh(X, Y, u_p, cmap='jet', shading='auto', vmin=-2, vmax=2)
    ax2.plot(gx, gy, 'k-', linewidth=2)
    ax2.set_title(f'PO Near-Field (Total Real)\n$N_s$ = {Ns_val}', fontsize=12)
    ax2.set_aspect('equal')
    fig.colorbar(c2, ax=ax2)
    
    # --- Subplot 3: ACS Graph (Cartesian to match image_aff8de.jpg) ---
    ax3 = fig.add_subplot(1, 3, 3)
    acs_m_db = 10 * np.log10(acs_m + 1e-12)
    acs_p_db = 10 * np.log10(acs_p + 1e-12)
    phi_deg = np.degrees(phi)
    
    ax3.plot(phi_deg, acs_m_db, label='MoM', color='red', linewidth=2)
    ax3.plot(phi_deg, acs_p_db, label='PO', color='blue', linestyle=':', linewidth=2)
    ax3.set_xlim(0, 360)
    ax3.set_ylim(-30, 25)
    ax3.grid(True)
    ax3.set_xlabel('Observation Angle $\\phi$ (deg)')
    ax3.set_ylabel('RCS $\\sigma$ (dB)')
    ax3.set_title('Bistatic RCS [dB]', fontsize=12)
    ax3.legend(loc='upper right')
    
    plt.tight_layout()
    
    # 3. Save to buffer and close figure to prevent memory leaks
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close(fig)
    
    return i, buf.getvalue()

def generate_ns_sweep_gif_parallel(output_filename="ellipse_Ns_sweep.gif", num_frames=30, max_workers=6):
    """
    Generates a GIF sweeping the number of boundary samples from 100 to 10000.
    """
    # Sweep Ns from 1 to 10000. 
    # Using np.geomspace focuses more frames on the lower Ns values where 
    # the field changes most dramatically before converging. 
    # If you prefer a strictly linear step, change `geomspace` to `linspace`.
    Ns_values = np.geomspace(1, 3000, num_frames).astype(int)
    
    # Package arguments for the worker function
    tasks = [(i, Ns_values[i], num_frames) for i in range(num_frames)]
    frames_data = [None] * num_frames
    
    print(f"Starting parallel generation of {num_frames} frames (Ns: {Ns_values[0]} -> {Ns_values[-1]})...")
    
    # Execute the tasks in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(render_single_frame, tasks)
        for i, img_bytes in results:
            frames_data[i] = imageio.imread(io.BytesIO(img_bytes))
            
    print("Compiling GIF...")
    imageio.mimsave(output_filename, frames_data, fps=6, loop=0)
    print(f"Success! Saved as {output_filename}")

if __name__ == "__main__":
    generate_ns_sweep_gif_parallel(max_workers=8)
