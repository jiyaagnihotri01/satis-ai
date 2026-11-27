# Run SatisAI Phase 3 in Google Colab

1. Open a new Colab notebook and run:

```python
from google.colab import files
files.upload()  # Choose SatisAI_Phase3_Dashboard.zip
!unzip -oq SatisAI_Phase3_Dashboard.zip
%cd SatisAI_Phase3_Dashboard
!pip -q install -r requirements.txt
```

2. In a new cell, run:

```python
import subprocess, time
server = subprocess.Popen(['streamlit','run','app.py','--server.port','8501','--server.address','0.0.0.0','--server.headless','true'], stdout=open('/tmp/satisai_streamlit.log','w'), stderr=subprocess.STDOUT)
time.sleep(5)
print('Server process:', server.pid)
```

3. In a new cell, run:

```python
from google.colab import output
output.serve_kernel_port_as_window(8501)
```

The app should open in a new Colab-served browser window. If this API is unavailable in your Colab environment, run the app locally using the README instructions instead. Keep the Colab runtime active while using the app.
