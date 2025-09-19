# E2E Facility Layout Planning Workflow


### LLMOps for End-to-End Automation in Facility Layout Planning: Methodology and Application
(7th International Conference on Industry of the Future and Smart Manufacturing)

This repository contains experimental code that accompanies the conference paper. The code demonstrates a prototype LLMOps-empowered workflow for facility layout planning (FLP). Note: this is experimental code and not intended for direct production deployment.


<figure style="text-align:center; margin: 0 0 1rem 0;">
    <img src="docs/images/Overview.png" alt="Overview of the proposed LLM-based multi-agent system" style="max-width:100%;height:auto;" />
    <figcaption style="font-size:0.82rem; color: #666; margin-top: 0.4rem;">Overview of the proposed LLM-based multi-agent system</figcaption>
</figure>

## 🏭 Overview

This project provides a comprehensive solution for facility layout planning problems (FLP) using:

- **MCP Servers**: Modular services for coordinate calculations and layout optimization
- **Nevergrad Integration**: Multiple optimization algorithms for finding optimal layouts
- **Dify Workflow**: LLM-powered workflow for intelligent facility planning
- **Distance Matrix Calculation**: Efficient shortest path algorithms for facility layouts
- **Visualization**: Matplotlib-based layout plotting and result visualization

## 📁 Project Structure

```text
e2e-flp-llmops/
├── MCP/                           # Model Context Protocol servers
│   ├── server_coord_mcp.py       # Coordinate and distance matrix calculations
│   └── server_optimization_mcp.py # Layout optimization using Nevergrad
├── Dify/                          # Dify workflow configuration
│   └── Facility Layout Planning Workflow.yml
├── res/                           # Resource folder for generated outputs
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🚀 Features

This project implements the core components described in the paper. The implementation is organized around an LLMOps multi-agent workflow and a set of external MCP tools. Key capabilities include:

- LLMOps multi-agent orchestration: a pipeline of specialized agents (data processing, optimization, and summary/visualization) coordinated through function-calling and the MCP interface. Agents use system/user prompts and structured context to limit hallucination and produce consistent outputs.

- Data processing and image parsing: vision-enabled LLM agents extract room dimensions and door positions from layout images and convert them to a structured JSON schema suitable for downstream processing.

- Distance matrix calculation: door-to-door distances are computed using a domain-specific procedure that handles same-row/same-side direct paths, opposite-side detours, and U-shaped cross-row paths. Distances drive the transport-cost objective used by the optimizer.

- Optimization executor: the implementation integrates classical optimizers (via Nevergrad) and enforces spatial constraints such as a module-length <= 80% of assigned room length.

- Visualization and reporting: a summary agent generates layout plots and a human-readable analysis of optimization results; plots can be saved to the `res/` folder and published via a lightweight FastMCP/HTTP server for review.

- Integration with Dify and MCP: the demo workflow uses Dify for low-code orchestration and MCP (Model Context Protocol) servers for tool endpoints, enabling standardized function-calling and reproducible tool interfaces.


## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- pip package manager

## Dify Docker Deployment

Official docs:
[Dify self-hosted (docker-compose)](https://docs.dify.ai/en/getting-started/install-self-hosted/docker-compose)

Quick install (fetch latest release tag and start with docker compose):

```bash
git clone --branch "$(curl -s https://api.github.com/repos/langgenius/dify/releases/latest | jq -r .tag_name)" https://github.com/langgenius/dify.git
cd dify/docker
docker compose up -d
```


### Setup

1. **Clone the repository**:

   ```bash
   git clone https://github.com/0xMA1024/e2e-flp-llmops.git
   cd e2e-flp-llmops
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:

   ```bash
   python -c "import numpy, fastmcp, nevergrad, matplotlib; print('All dependencies installed successfully')"
   ```

## 🎯 Usage

### Running MCP Servers

#### Coordinate Server

```bash
cd MCP
python server_coord_mcp.py
```

The server will start on `http://172.17.0.1:5000/matrix_calculation`


#### Optimization Server

```bash
cd MCP
python server_optimization_mcp.py
```

Access optimization tools and visualization at the configured endpoint on `http://172.17.0.1:5001/optimization`

#### Note about FastMCP Host
Note about the default host `http://172.17.0.1`

This project uses Dify installed in Docker. Containers run inside an isolated network namespace and may not be reachable on all host IPs. On many Docker setups the host's Docker bridge or container host is reachable at a private address such as `172.17.0.1`. We use that address in examples because it is commonly the bridge gateway address that containers use to reach the host.

How to find the correct IP on your machine

Linux examples:

```bash
# list docker networks and find bridge network name (usually "bridge")
docker network ls

# inspect the bridge network to see subnet/gateway
docker network inspect bridge

# or inspect a running container to find its IP and the gateway
docker inspect <container-name-or-id> --format '{{json .NetworkSettings}}' | jq
```

Windows / PowerShell examples:

```powershell
# inspect a container network settings
docker inspect <container-name-or-id> | ConvertFrom-Json | Select-Object -ExpandProperty NetworkSettings

# list IP addresses on Windows host to look for the docker bridge
Get-NetIPAddress | Where-Object { $_.InterfaceAlias -like '*vEthernet*' -or $_.InterfaceAlias -like '*Docker*' }
```




## 📊 Dify Workflow Integration

1. **Import the workflow**: Use the YAML file in the `Dify/` folder
2. **Configure endpoints**: Set MCP server URLs in `Tool` settings. If the MCP file is modified, it needs to be updated again in Dify.
3. **Run facility planning**: Input facility requirements and get optimized layouts

<figure style="text-align:center; margin: 0 0 1rem 0;">
    <img src="docs/images/Dify_MCP_import.png" alt="Dify's MCP tool import and update" style="width:50%; height:auto;" />
    <figcaption style="font-size:0.82rem; color: #666; margin-top: 0.4rem;">Dify's MCP tool import and update</figcaption>
</figure>



## 🔧 Configuration

### MCP Server Settings

- **Host**: Default `172.17.0.1` (Docker network)
- **Port**: Default `5000` and `5001`
- **Logging**: Configurable via Python logging module

<figure style="text-align:center; margin: 0 0 1rem 0;">
    <img src="docs/images/UI.png" alt="Import Dify Workflow's DSL/YML file" style="max-width:100%;height:auto;" />
    <figcaption style="font-size:0.82rem; color: #666; margin-top: 0.4rem;">Import Dify Workflow's DSL/YML file</figcaption>
</figure>





## 📞 Support

For questions, issues, or contributions, please:

1. Check existing issues in the GitHub repository
2. Create a new issue with detailed description
3. When the problem involves an LLM agent, include the LLM provider/model and runtime parameters you used (this helps debugging).
    Example:
    - Provider/model: gpt-4.1-mini-2025-04-14
    - Temperature: 0.8
    - Top-p: 0.9
    - Presence penalty: 0.1
    - Frequency penalty: 0.1
    - Max tokens: 6000




## Citation

If you find this work useful, please consider citing the conference paper:

```bibtex
@inproceedings
Update coming soon
```

## Acknowledgements and Funding

This research is funded by the German Federal Ministry of Research, Technology and Space (BMFTR) under the project GenAI4FFD. We sincerely appreciate the support provided by the German Aerospace Center (DLR), the Fraunhofer IFF, and our industrial partners for their cooperation.


## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


---
