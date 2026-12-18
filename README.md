# jasp-mixed-models

Classical & Bayesian Linear and Generalized Linear Mixed Models module for NEO JASP (Python SDK + jasp-graphs + pure NumPy/SciPy + jaspbayes-rs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs) + [`jasp-stats/jaspBayesCore`](https://github.com/jasp-stats/jaspBayesCore).

## Analyses Included
- `MixedModelsLMM`
- `MixedModelsGLMM`
- `MixedModelsBLMM`
- `MixedModelsBGLMM`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-mixed-models.git

# Run module test suite
pytest tests
```
