# Predicting NBA Player Minutes Played (CS 506 Final Project)

**Presentation Video (10 Minutes):** `[PASTE YOUR UNLISTED YOUTUBE LINK HERE]`

**Team Members:** Soham Patel, Om Patel, Siddarth Praveen, Harsha Anand

---

## 1. How to Build, Run, and Test the Code

### Supported Environment
- **OS:** macOS, Linux, or Windows (tested on macOS Sonoma & Ubuntu Linux via GitHub Actions)
- **Python:** Python 3.10+ (tested on Python 3.12)
- **Key Libraries:** `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `nba_api`, `pytest`

### Quick Start (Makefile)
Clone the repository and run the following commands from the project root:

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# 2. Install all dependencies
make install

# 3. Run the full reproducible pipeline (process data -> generate 11 EDA plots -> train models & generate 8 modeling plots)
make all

# 4. Run automated unit tests
make test