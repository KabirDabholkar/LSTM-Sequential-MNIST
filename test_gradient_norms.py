#!/usr/bin/env python3
"""
Test script to demonstrate gradient norm logging functionality.
This script shows how gradient norms are logged during training.
"""

import subprocess
import sys

def test_gradient_norms():
    """Test the gradient norm logging functionality"""
    print("Testing gradient norm logging functionality...")
    print("=" * 60)
    
    # Test with minimal dataset to see gradient norms quickly
    config_file = "configs/mnist_binary_4_9.py"
    
    # Command to run with minimal dataset to see gradient norms
    cmd = [sys.executable, "main.py", config_file, "--minimal"]
    
    print(f"Running command: {' '.join(cmd)}")
    print("This will train on 2 samples and log gradient norms for each batch.")
    print("Look for lines containing 'grad_norm/' in the output.")
    print()
    
    try:
        # Run the command and capture output
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        
        if result.returncode == 0:
            print("✅ SUCCESS: Training completed with gradient norm logging!")
            print("\nSample output lines with gradient norms:")
            
            # Extract lines containing gradient norm information
            output_lines = result.stdout.split('\n')
            grad_norm_lines = [line for line in output_lines if 'grad_norm/' in line]
            
            if grad_norm_lines:
                for line in grad_norm_lines[:5]:  # Show first 5 lines
                    print(f"  {line}")
                if len(grad_norm_lines) > 5:
                    print(f"  ... and {len(grad_norm_lines) - 5} more gradient norm entries")
            else:
                print("  No gradient norm lines found in output")
                
        else:
            print("❌ ERROR: Training failed!")
            print("\nError output:")
            print(result.stderr)
            
    except subprocess.TimeoutExpired:
        print("⏰ TIMEOUT: Training took too long (120 seconds)")
    except Exception as e:
        print(f"❌ EXCEPTION: {e}")

def explain_gradient_norms():
    """Explain what gradient norms mean and how to interpret them"""
    print("\n" + "=" * 60)
    print("GRADIENT NORM EXPLANATION")
    print("=" * 60)
    
    print("""
Gradient norms are logged for each parameter during training. Here's what they mean:

1. **grad_norm/total**: The L2 norm of all gradients combined
   - High values (>10) might indicate exploding gradients
   - Very low values (<0.001) might indicate vanishing gradients

2. **grad_norm/max**: The maximum gradient norm across all parameters
   - Useful for identifying which parameter has the largest gradient

3. **grad_norm/{parameter_name}**: Individual parameter gradient norms
   - Examples: grad_norm/lstm.weight_ih_l0, grad_norm/linear.weight
   - Helps identify which layers have the largest gradients

4. **grad_norm/params_with_grad**: Number of parameters that have gradients
   - Should equal total_params unless some parameters are frozen

5. **grad_norm/total_params**: Total number of parameters in the model

INTERPRETATION:
- Normal training: grad_norm/total typically between 0.1 and 10
- Exploding gradients: grad_norm/total > 100
- Vanishing gradients: grad_norm/total < 0.001
- Gradient clipping helps when grad_norm/total is too high

The gradient norms are calculated BEFORE gradient clipping, so you can see
the raw gradient magnitudes that trigger clipping.
""")

if __name__ == "__main__":
    test_gradient_norms()
    explain_gradient_norms()
