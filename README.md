## How to Setup

```bash
# 1. Clone the repository
https://github.com/HydrogenDrinker/Paper-Looker.git

# 2. Create a virtual environment
conda create -n paperlooker python=3.10

# 3. Activate the virtual environment
conda activate paperlooker

# 4. Install dependencies
pip install -r requirements.txt

# 5. Create a .env file in the same directory as main.py and app.py
# It should contain the following variables:
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key_here # this is from https://cloud.llamaindex.ai
GEMINI_API_KEY=your_gemini_api_key_here           # this is from https://aistudio.google.com/app/apikey
```

## How to Run

### CLI Mode

```bash
conda activate paperlooker
cd your_path
python main.py
```

### Gradio Web UI

```bash
conda activate paperlooker
cd your_path
python app.py
# Opens at http://localhost:7860
```