# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an AI Tools Workshop repository that contains:
- A Python-based AI tools workshop using OpenAI, MCP, and transformers libraries
- An Antora-based documentation site in the `workshop/` directory
- Workshop exercises and setup instructions for AI tool development

## Architecture

### Python Components
- **Main Application**: `main.py` - Entry point for the Python workshop application
- **Dependencies**: Managed via `pyproject.toml` using `uv` package manager
- **Key Libraries**: OpenAI, MCP (Model Context Protocol), transformers, torch, Jupyter

### Documentation Site (workshop/)
- **Static Site Generator**: Built with Antora 3.x
- **Build System**: Gulp-based with BrowserSync for live reload
- **Content Structure**: Modular documentation in `docs/modules/ROOT/pages/`
- **UI Components**: Custom UI in `supplemental-ui/` and `ui-bundle/`

## Development Commands

### Python Development
```bash
# Install dependencies using uv
uv pip install -r requirements.txt

# Run the main application
python main.py

# Start Jupyter notebook
jupyter notebook
```

### Documentation Site
```bash
# Navigate to workshop directory
cd workshop

# Install Node dependencies
npm install

# Development server with live reload
npm run dev

# Build the full workshop site
npm run workshop

# Clean build artifacts
npm run clean
```

## Key Directories

- `/workshop/` - Antora documentation site
- `/workshop/docs/modules/ROOT/pages/` - Workshop content pages
- `/workshop/docs/modules/ROOT/pages/exercise/` - Workshop exercises
- `/workshop/docs/modules/ROOT/pages/setup/` - Setup instructions
- `/workshop/build/site/` - Generated static site output

## Testing and Quality

The workshop directory uses Gulp for build automation with the following tasks:
- `default`: Clean, build, serve with watch mode
- `workshopSite`: Full build with remote content pulling
- `clean`: Remove build and cache directories

## Important Notes

- Python version: 3.12+ required (see `.python-version`)
- The workshop uses Antora for documentation, which pulls content from YAML configuration in `antora-playbook.yml`
- BrowserSync runs on default port for live development