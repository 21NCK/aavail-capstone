#!/usr/bin/env bash
# run_tests.sh — Run all AAVAIL capstone unit tests with a single command.
# Usage: bash run_tests.sh

set -e

echo "=============================================="
echo "  AAVAIL Revenue Forecasting — Test Suite"
echo "=============================================="
echo ""

PASS=0
FAIL=0

run_suite() {
    local name="$1"
    local module="$2"
    echo ">>> Running: $name"
    if python -m pytest "$module" -v --tb=short 2>&1; then
        echo "    ✓ $name passed"
        PASS=$((PASS + 1))
    else
        echo "    ✗ $name FAILED"
        FAIL=$((FAIL + 1))
    fi
    echo ""
}

run_suite "API tests"     "tests/test_api.py"
run_suite "Model tests"   "tests/test_model.py"
run_suite "Logging tests" "tests/test_logging.py"

echo "=============================================="
echo "  Results: $PASS passed, $FAIL failed"
echo "=============================================="

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
