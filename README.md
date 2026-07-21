# PINN-Small_World

Physics-Informed Neural Networks (PINNs) applied to Small World Networks - A comparative study of baseline Graph Convolutional Networks and physics-inspired approaches.

## 📋 Overview

This repository explores the application of Physics-Informed Neural Networks over Small World Networks. It presents a progression from baseline implementations to advanced physics-inspired neural architectures, demonstrating the benefits of incorporating domain knowledge into neural network training.

## 📁 Project Structure

The project consists of three Jupyter notebooks that build upon each other:

1. **Baseline - Graph Convolution Neural Network.ipynb**
   - Implementation of a baseline Graph Convolutional Neural Network (GCN)
   - Establishes foundational performance benchmarks
   - Demonstrates standard GCN architecture applied to network data

2. **Physics Inspired Neural Network Over Baseline.ipynb**
   - Extends the baseline GCN with physics-informed constraints
   - Incorporates domain knowledge into the learning process
   - Compares performance improvements over the baseline approach
   - Demonstrates enhanced model generalization through physics priors

3. **Small World Implementation Over PINN.ipynb**
   - Full integration of Small World properties into Physics-Informed Neural Networks
   - Explores network characteristics and small-world phenomena
   - Advanced architecture combining graph convolutions with physics constraints
   - Final optimized implementation leveraging both approaches

## 🎯 Key Concepts

### Physics-Informed Neural Networks (PINNs)
- Neural networks constrained by known physics laws and domain knowledge
- Improved generalization and reduced data requirements
- Better extrapolation beyond training data

### Graph Convolutional Networks (GCN)
- Neural networks designed to work with graph-structured data
- Message-passing framework for learning node representations
- Effective for network analysis and prediction tasks

### Small World Networks
- Networks exhibiting both clustering and short average path lengths
- Common in real-world systems (social networks, neural networks, etc.)
- Balance between local and global connectivity

## 🚀 Getting Started

### Prerequisites

- Python 3.7+
- Jupyter Notebook or JupyterLab
- Common ML/DL libraries:
  - TensorFlow or PyTorch
  - NumPy
  - SciPy
  - NetworkX (for graph operations)
  - Matplotlib/Seaborn (for visualization)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/SaurabhRaj-110/PINN-Small_World.git
cd PINN-Small_World
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook:
```bash
jupyter notebook
```

4. Open and run the notebooks in order:
   - Start with `Baseline - Graph Convolution Neural Network.ipynb`
   - Then `Physics Inspired Neural Network Over Baseline.ipynb`
   - Finally `Small World Implementation Over PINN.ipynb`

## 📊 Methodology

The notebooks follow a structured progression:

1. **Baseline Development**: Establish GCN performance on small world networks
2. **Physics Integration**: Introduce physical constraints to improve learning
3. **Advanced Implementation**: Combine small-world properties with physics-informed training

Each step includes:
- Theoretical background
- Model architecture explanation
- Implementation details
- Performance evaluation and comparison
- Visualization of results

## 🔬 Use Cases

- Network analysis and prediction
- Molecular and chemical system modeling
- Social network analysis
- Power grid optimization
- Neural system simulation
- Recommendation systems

## 📈 Performance Metrics

The notebooks include comprehensive evaluation of:
- Model accuracy and loss metrics
- Generalization capabilities
- Computational efficiency
- Comparison with baseline approaches

## 💡 Key Findings

By progressively adding physics constraints and incorporating small-world network properties, the project demonstrates:
- Improved model performance and stability
- Better extrapolation on unseen data
- More interpretable learned representations
- Practical advantages of physics-informed learning

## 🛠️ Technologies Used

- **Deep Learning**: TensorFlow/PyTorch
- **Graph Processing**: NetworkX, Graph Neural Networks
- **Scientific Computing**: NumPy, SciPy
- **Visualization**: Matplotlib, Seaborn
- **Notebooks**: Jupyter

## 📝 Notes

- Each notebook is self-contained and can be run independently
- Intermediate results and visualizations are included in the notebooks
- Code is well-commented for educational clarity
- Adapt hyperparameters based on your specific use case

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report issues
- Suggest improvements
- Submit pull requests
- Extend the implementation

## 📄 License

This project is open source and available for academic and research purposes.

## 👤 Author

[SaurabhRaj-110](https://github.com/SaurabhRaj-110)

## 📚 References

For more information on related topics:
- Graph Neural Networks: [Kipf & Welling, 2017](https://arxiv.org/abs/1609.02907)
- Physics-Informed Neural Networks: [Raissi et al., 2019](https://arxiv.org/abs/1711.10566)
- Small World Networks: [Watts & Strogatz, 1998](https://www.nature.com/articles/30918)

## ⭐ Support

If you find this project useful, please consider giving it a star!

---

**Created**: 2026  
**Last Updated**: July 2026  
**Repository**: [SaurabhRaj-110/PINN-Small_World](https://github.com/SaurabhRaj-110/PINN-Small_World)
