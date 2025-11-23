#!/bin/bash

# Main execution script for Image Captioning and What-If Scenario Generation
# This script provides easy access to all main functionalities

set -e  # Exit on error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print colored message
print_msg() {
    color=$1
    message=$2
    echo -e "${color}${message}${NC}"
}

# Print header
print_header() {
    echo ""
    echo "================================================================================"
    print_msg "$BLUE" "$1"
    echo "================================================================================"
    echo ""
}

# Check if Python is available
check_python() {
    if ! command -v python &> /dev/null && ! command -v python3 &> /dev/null; then
        print_msg "$RED" "Error: Python not found. Please install Python 3.8 or higher."
        exit 1
    fi

    # Use python3 if available, otherwise python
    if command -v python3 &> /dev/null; then
        PYTHON_CMD="python3"
    else
        PYTHON_CMD="python"
    fi
}

# Install dependencies
install_deps() {
    print_header "Installing Dependencies"

    print_msg "$YELLOW" "Installing required packages from requirements.txt..."
    $PYTHON_CMD -m pip install -r requirements.txt

    print_msg "$GREEN" "✓ Dependencies installed successfully!"
}

# Run demo
run_demo() {
    print_header "Running Demo (No Training Required)"

    cd src
    $PYTHON_CMD demo.py
    cd ..
}

# Train BLIP model
train_model() {
    print_header "Training BLIP Model"

    print_msg "$YELLOW" "Starting training... This may take 2-4 hours on GPU"
    print_msg "$YELLOW" "Press Ctrl+C to stop training at any time"

    cd src
    $PYTHON_CMD train_blip.py
    cd ..

    print_msg "$GREEN" "✓ Training completed!"
}

# Run full pipeline
run_pipeline() {
    print_header "Running Full Pipeline"

    cd src
    $PYTHON_CMD pipeline.py
    cd ..

    print_msg "$GREEN" "✓ Pipeline completed!"
}

# Test caption generation
test_caption() {
    print_header "Testing Caption Generation"

    cd src
    $PYTHON_CMD -c "from caption_generator import demo; demo()"
    cd ..
}

# Test scenario generation
test_scenario() {
    print_header "Testing Scenario Generation"

    cd src
    $PYTHON_CMD -c "from scenario_generator import demo; demo()"
    cd ..
}

# Test evaluator
test_evaluator() {
    print_header "Testing Evaluation Metrics"

    cd src
    $PYTHON_CMD -c "from evaluator import demo; demo()"
    cd ..
}

# Show help
show_help() {
    print_header "Image Captioning & What-If Scenario Generation"

    echo "Usage: ./run.sh [command]"
    echo ""
    echo "Commands:"
    echo "  install      - Install all required dependencies"
    echo "  demo         - Run demo with pretrained models (no training needed)"
    echo "  train        - Train BLIP model on cartoon dataset"
    echo "  pipeline     - Run full pipeline (caption + scenarios + evaluation)"
    echo "  test-caption - Test caption generation only"
    echo "  test-scenario - Test scenario generation only"
    echo "  test-eval    - Test evaluation metrics only"
    echo "  all          - Run everything (install + train + pipeline)"
    echo "  help         - Show this help message"
    echo ""
    echo "Examples:"
    echo "  ./run.sh install      # Install dependencies"
    echo "  ./run.sh demo         # Quick demo without training"
    echo "  ./run.sh train        # Train the model"
    echo "  ./run.sh pipeline     # Run complete pipeline"
    echo ""
}

# Main script
main() {
    check_python

    # If no arguments, show help
    if [ $# -eq 0 ]; then
        show_help
        exit 0
    fi

    # Parse command
    case "$1" in
        install)
            install_deps
            ;;
        demo)
            run_demo
            ;;
        train)
            train_model
            ;;
        pipeline)
            run_pipeline
            ;;
        test-caption)
            test_caption
            ;;
        test-scenario)
            test_scenario
            ;;
        test-eval)
            test_evaluator
            ;;
        all)
            install_deps
            train_model
            run_pipeline
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            print_msg "$RED" "Unknown command: $1"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# Run main function
main "$@"
