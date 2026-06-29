import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import io
import warnings
import os
from concurrent.futures import ProcessPoolExecutor

# Import the physics engine from your existing file
from Engine.nescafe import compute_shape_rcs_fields

# Ignore plotting warnings for clean execution
warnings.filterwarnings('ignore')

def render_single_frame(args):
    """
    Worker function to compute and render a single frame independently.
    """
    i, w_val, h_val, r_val, num_frames = args
    
    print(f"Rendering frame {i+1}/{num_frames} (Corner Radius r={r_val:.2f}) on PID {os.getpid()}...")
    
    # 1. Compute Physics for the Rectangle shape
    # p1 = width (w), p2 = height (h), p3 = corner radius (r)
    phi, acs_m, acs_p, X, Y, u_m, u_p, gx, gy = compute_shape_rcs_fields(
        'rectangle', w_val, h_val, r_val
    )
    
    # 2. Render Figure
    fig = plt.figure(figsize=(18, 6))
    
    # --- Subplot 1: Total Field MoM ---
    ax1 = fig.add_subplot(1, 3, 1)
    c1 = ax1.pcolormesh(X, Y, u_m, cmap='jet' ,shading='auto', vmin=-2, vmax=2)
    ax1.plot(gx, gy, 'k-', linewidth=2)
    ax1.set_title(f'Total Field (MoM)\nRadius r = {r_val:.2f}', fontsize=14)
    ax1.set_aspect('equal')
    fig.colorbar(c1, ax=ax1) 
    
    # --- Subplot 2: Total Field PO ---
    ax2 = fig.add_subplot(1, 3, 2)
    c2 = ax2.pcolormesh(X, Y, u_p,cmap='jet' ,shading='auto', vmin=-2, vmax=2)
    ax2.plot(gx, gy, 'k-', linewidth=2)
    ax2.set_title(f'Total Field (PO)\nRadius r = {r_val:.2f}', fontsize=14)
    ax2.set_aspect('equal')
    fig.colorbar(c2, ax=ax2) 
    
    # --- Subplot 3: ACS Graph (Polar) ---
    ax3 = fig.add_subplot(1, 3, 3, projection='polar')
    acs_m_db = 10 * np.log10(acs_m + 1e-12)
    acs_p_db = 10 * np.log10(acs_p + 1e-12)
    ax3.plot(phi, acs_m_db, label='MoM', color='blue', linewidth=2)
    ax3.plot(phi, acs_p_db, label='PO', color='red', linestyle='--', linewidth=2)
    ax3.set_ylim(-15, 25) 
    ax3.set_title('ACS (dB)', fontsize=14)
    ax3.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))
    
    plt.tight_layout()
    
    # 3. Save to buffer and close figure to prevent memory leaks
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100)
    plt.close(fig)
    
    return i, buf.getvalue()

def generate_rectangle_smoothing_gif(output_filename="rectangle_smoothing.gif", num_frames=30, max_workers=6):
    """
    Generates a GIF morphing a shape from a circle to a square by adjusting corner radius.
    """
    # Fix width and height to form a base square
    w_val = 2.0
    h_val = 2.0
    
    # Sweep corner radius from 1.0 (circle) down to 0.0 (sharp square)
    r_values = np.linspace(1.0, 0.0, num_frames)
    
    # Package arguments for the worker function
    tasks = [(i, w_val, h_val, r_values[i], num_frames) for i in range(num_frames)]
    
    # Pre-allocate array to hold the final frames in the correct order
    frames_data = [None] * num_frames
    
    print(f"Starting parallel generation of {num_frames} frames using {max_workers} worker processes...")
    
    # Execute the tasks in parallel
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = executor.map(render_single_frame, tasks)
        
        for i, img_bytes in results:
            frames_data[i] = imageio.imread(io.BytesIO(img_bytes))
            
    print("Compiling GIF...")
    imageio.mimsave(output_filename, frames_data, fps=6, loop=0)
    print(f"Success! Saved as {output_filename}")

if __name__ == "__main__":
    generate_rectangle_smoothing_gif(max_workers=8)
