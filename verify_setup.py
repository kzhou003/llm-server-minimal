#!/usr/bin/env python3
"""
Verify that all required packages are available
"""
import sys

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name.replace("-", "_")
    
    try:
        __import__(import_name)
        return True, None
    except ImportError as e:
        return False, str(e)

def main():
    print("=" * 70)
    print("LLM Server Setup Verification")
    print("=" * 70)
    print()
    
    packages = [
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("pydantic", "pydantic"),
        ("httpx", "httpx"),
    ]
    
    results = []
    all_ok = True
    
    for package, import_name in packages:
        ok, error = check_package(package, import_name)
        status = "✓" if ok else "✗"
        results.append((package, ok, error))
        if not ok:
            all_ok = False
        print(f"{status} {package:<20} {'OK' if ok else 'MISSING'}")
        if error:
            print(f"  Error: {error}")
    
    print()
    print("=" * 70)
    
    if all_ok:
        print("✓ All packages installed successfully!")
        print()
        print("You can now run:")
        print("  uv run python minimal_server.py")
        print("  uv run python dynamic_batching_server.py")
        print("  uv run python continuous_batching_server.py")
        return 0
    else:
        print("✗ Some packages are missing!")
        print()
        print("Install with:")
        print("  uv sync")
        return 1

if __name__ == "__main__":
    sys.exit(main())
