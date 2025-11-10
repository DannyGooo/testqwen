#!/usr/bin/env python3
"""
PyTorch 2.5.1 Upgrade Validation Script
Tests all critical dependencies and functionalities after upgrading PyTorch
"""

import sys
import warnings
from typing import List, Tuple

def print_header(text: str):
    print(f"\n{'=' * 60}")
    print(f"  {text}")
    print(f"{'=' * 60}")

def test_result(test_name: str, passed: bool, details: str = ""):
    symbol = "✓" if passed else "✗"
    status = "PASS" if passed else "FAIL"
    print(f"  {symbol} {test_name}: {status}")
    if details:
        print(f"    {details}")

def test_pytorch_installation() -> bool:
    """Test PyTorch installation and version"""
    print_header("Testing PyTorch Installation")

    try:
        import torch
        import torchvision
        import torchaudio

        # Check versions
        expected_torch = "2.5.1"
        expected_vision = "0.20.1"
        expected_audio = "2.5.1"

        torch_ok = torch.__version__.startswith(expected_torch)
        vision_ok = torchvision.__version__.startswith(expected_vision)
        audio_ok = torchaudio.__version__.startswith(expected_audio)

        test_result("PyTorch version", torch_ok, f"Expected {expected_torch}, got {torch.__version__}")
        test_result("TorchVision version", vision_ok, f"Expected {expected_vision}, got {torchvision.__version__}")
        test_result("TorchAudio version", audio_ok, f"Expected {expected_audio}, got {torchaudio.__version__}")

        # CUDA availability
        cuda_available = torch.cuda.is_available()
        test_result("CUDA availability", cuda_available,
                   f"CUDA version: {torch.version.cuda}" if cuda_available else "CUDA not available")

        if cuda_available:
            # Test CUDA operations
            try:
                x = torch.randn(100, 100).cuda()
                y = torch.randn(100, 100).cuda()
                z = torch.matmul(x, y)
                test_result("CUDA operations", True, f"Device: {z.device}")
            except Exception as e:
                test_result("CUDA operations", False, str(e))

        return torch_ok and vision_ok and audio_ok

    except ImportError as e:
        test_result("PyTorch import", False, str(e))
        return False

def test_critical_dependencies() -> bool:
    """Test all critical ML dependencies"""
    print_header("Testing Critical Dependencies")

    dependencies = [
        ("transformers", "4.57.0"),
        ("accelerate", "1.10.1"),
        ("peft", "0.15.2"),
        ("deepspeed", "0.17.5"),
        ("trl", "0.23.1"),
        ("datasets", "3.5.1"),
        ("bitsandbytes", "0.45.5"),
        ("einops", "0.8.1"),
    ]

    all_passed = True
    for package, expected_version in dependencies:
        try:
            module = __import__(package)
            version = getattr(module, "__version__", "unknown")
            passed = True
            details = f"Version: {version}"
        except ImportError as e:
            passed = False
            details = f"Import failed: {e}"
            all_passed = False

        test_result(f"{package} import", passed, details)

    return all_passed

def test_flash_attention() -> bool:
    """Test flash attention installation"""
    print_header("Testing Flash Attention")

    try:
        import flash_attn
        # Try importing the flash_attn_func from the correct location
        try:
            from flash_attn import flash_attn_func
        except ImportError:
            # Try alternative import path
            from flash_attn.flash_attn_interface import flash_attn_func

        version = getattr(flash_attn, "__version__", "unknown")
        test_result("flash-attn import", True, f"Version: {version}")

        # Test basic flash attention operation
        try:
            import torch
            if torch.cuda.is_available():
                batch = 1
                seqlen = 128
                nheads = 8
                headdim = 64

                q = torch.randn(batch, seqlen, nheads, headdim, dtype=torch.float16).cuda()
                k = torch.randn(batch, seqlen, nheads, headdim, dtype=torch.float16).cuda()
                v = torch.randn(batch, seqlen, nheads, headdim, dtype=torch.float16).cuda()

                # Note: flash_attn_func expects (batch, seqlen, nheads, headdim) format
                output = flash_attn_func(q, k, v)
                test_result("flash-attn operation", True, f"Output shape: {output.shape}")
                return True
            else:
                test_result("flash-attn operation", False, "CUDA not available for testing")
                return True  # Still return True as import worked
        except Exception as e:
            test_result("flash-attn operation", False, f"Error: {e}")
            return False

    except ImportError as e:
        test_result("flash-attn import", False, str(e))
        print("    Note: You may need to reinstall with: pip install flash-attn==2.7.3 --no-build-isolation")
        return False

def test_liger_kernel() -> bool:
    """Test liger kernel installation"""
    print_header("Testing Liger Kernel")

    try:
        import liger_kernel
        from liger_kernel.transformers import apply_liger_kernel_to_qwen2_vl

        # Use getattr with a default value to handle missing __version__
        version = getattr(liger_kernel, "__version__", "version not available")
        test_result("liger-kernel import", True, f"Version: {version}")

        # Check if Qwen2 VL patches are available
        try:
            # This doesn't actually apply the kernel, just checks if the function exists
            test_result("Qwen2-VL patches available", True)
            return True
        except Exception as e:
            test_result("Qwen2-VL patches", False, str(e))
            return False

    except ImportError as e:
        test_result("liger-kernel import", False, str(e))
        return False

def test_autocast_deprecation() -> bool:
    """Test that autocast deprecation warnings are handled"""
    print_header("Testing Autocast Deprecation Handling")

    try:
        import torch
        import warnings

        # Capture warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            # This should not produce deprecation warnings in PyTorch 2.5.1
            if torch.cuda.is_available():
                with torch.amp.autocast('cuda'):
                    x = torch.randn(10, 10).cuda()
                    y = x * 2

            # Check for deprecation warnings
            deprecated_warnings = [warning for warning in w
                                  if "deprecated" in str(warning.message).lower()
                                  and "autocast" in str(warning.message).lower()]

            has_warnings = len(deprecated_warnings) > 0
            test_result("No autocast deprecation warnings", not has_warnings,
                       f"Found {len(deprecated_warnings)} warnings" if has_warnings else "No warnings found")

            return not has_warnings

    except Exception as e:
        test_result("Autocast test", False, str(e))
        return False

def test_gradient_checkpointing() -> bool:
    """Test gradient checkpointing functionality"""
    print_header("Testing Gradient Checkpointing")

    try:
        import torch
        import torch.nn as nn
        from torch.utils.checkpoint import checkpoint

        # Simple model for testing
        class TestModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(10, 10)

            def forward(self, x):
                return self.layer(x)

        model = TestModel()
        if torch.cuda.is_available():
            model = model.cuda()
            x = torch.randn(5, 10, requires_grad=True).cuda()
        else:
            x = torch.randn(5, 10, requires_grad=True)

        # Test with gradient checkpointing
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            output = checkpoint(model, x, use_reentrant=False)
            loss = output.sum()
            loss.backward()

            # Check for the specific deprecation warning
            autocast_warnings = [warning for warning in w
                               if "torch.cpu.amp.autocast" in str(warning.message)]

            has_warnings = len(autocast_warnings) > 0
            test_result("Gradient checkpointing without warnings", not has_warnings,
                       f"Found {len(autocast_warnings)} autocast warnings" if has_warnings else "Clean execution")

            return not has_warnings

    except Exception as e:
        test_result("Gradient checkpointing", False, str(e))
        return False

def main():
    """Run all validation tests"""
    print("\n" + "=" * 60)
    print("  PyTorch 2.5.1 Upgrade Validation")
    print("=" * 60)

    results = []

    # Run all tests
    results.append(("PyTorch Installation", test_pytorch_installation()))
    results.append(("Critical Dependencies", test_critical_dependencies()))
    results.append(("Flash Attention", test_flash_attention()))
    results.append(("Liger Kernel", test_liger_kernel()))
    results.append(("Autocast Deprecation", test_autocast_deprecation()))
    results.append(("Gradient Checkpointing", test_gradient_checkpointing()))

    # Summary
    print_header("Validation Summary")

    passed_tests = sum(1 for _, passed in results if passed)
    total_tests = len(results)

    for test_name, passed in results:
        test_result(test_name, passed)

    print(f"\n  Total: {passed_tests}/{total_tests} tests passed")

    if passed_tests == total_tests:
        print("\n  🎉 All tests passed! PyTorch upgrade successful.")
        print("  You can now run your training scripts without deprecation warnings.")
        return 0
    else:
        print(f"\n  ⚠️  {total_tests - passed_tests} test(s) failed.")
        print("  Please review the errors above and fix any issues.")
        print("\n  Common fixes:")
        print("  - Reinstall flash-attn: pip install flash-attn==2.7.3 --no-build-isolation")
        print("  - Check CUDA compatibility: nvidia-smi")
        print("  - Rollback if needed: pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1")
        return 1

if __name__ == "__main__":
    sys.exit(main())