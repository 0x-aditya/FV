# Design Document: AI-Accelerated Fluid Simulation

## Overview

The AI-accelerated fluid simulation system implements a hybrid approach that combines neural network predictions with traditional computational fluid dynamics (CFD) to achieve significant speedups while maintaining acceptable accuracy for CGI applications. The system uses a learned neural network to predict fluid evolution, validated and corrected by a physics-based solver running at reduced frequency or resolution.

The core innovation is the Hybrid_Predictor component that dynamically blends AI and physics predictions based on accuracy requirements and performance constraints. This allows artists to trade accuracy for speed interactively, enabling fast previews during creative iteration and high-quality final renders when needed.

### Key Design Decisions

1. **Neural Network Architecture**: Use a 3D U-Net architecture for the AI_Model, which has proven effective for volumetric data prediction and can capture multi-scale fluid features through its encoder-decoder structure with skip connections.

2. **Hybrid Blending Strategy**: Implement adaptive blending where the system automatically adjusts the AI-physics ratio based on detected prediction error, rather than using a fixed blend ratio throughout the simulation.

3. **Temporal Coherence**: Use recurrent connections in the neural network to maintain temporal coherence across frames, preventing flickering artifacts common in frame-by-frame prediction approaches.

4. **Data Format**: Use VDB (OpenVDB) as the primary internal representation for sparse volumetric data, enabling efficient storage and processing of fluid fields that are mostly empty space.

## Architecture

The system follows a modular architecture with clear separation between AI inference, physics computation, and orchestration logic:

```
┌─────────────────────────────────────────────────────────────┐
│                     Simulation_Engine                        │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              Orchestration Layer                       │ │
│  │  - Timestep management                                 │ │
│  │  - State management                                    │ │
│  │  - Configuration handling                              │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  ┌──────────────────┐  ┌──────────────────┐                │
│  │  Hybrid_Predictor │  │ Accuracy_Validator│               │
│  │  - Blend AI/Phys │  │ - Error metrics   │               │
│  │  - Adaptive ratio │  │ - Threshold check │               │
│  └──────────────────┘  └──────────────────┘                │
│           │                      │                           │
│  ┌────────┴────────┐    ┌───────┴────────┐                 │
│  │   AI_Model      │    │ Physics_Solver  │                 │
│  │  - 3D U-Net     │    │ - Navier-Stokes │                 │
│  │  - GPU inference│    │ - Pressure proj │                 │
│  └─────────────────┘    └─────────────────┘                 │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │              I/O Layer                                  │ │
│  │  - VDB export/import                                    │ │
│  │  - Alembic export                                       │ │
│  │  - Checkpoint management                                │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐ │
│  │         Visualization_Engine                            │ │
│  │  - Real-time preview                                    │ │
│  │  - Runtime metrics display                              │ │
│  │  - Interactive camera control                           │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

### Component Interaction Flow

1. **Initialization**: 
   - Simulation_Engine loads configuration
   - Initializes AI_Model and Physics_Solver
   - Sets up initial Simulation_State
   - Initializes Visualization_Engine for preview
   
2. **Timestep Loop**:
   - AI_Model predicts next state from current state
   - Physics_Solver computes next state (at reduced frequency or resolution)
   - Accuracy_Validator compares predictions and computes error metrics
   - Hybrid_Predictor blends AI and physics predictions based on error and configuration
   - Simulation_State is updated with blended result
   - Visualization_Engine updates preview and runtime metrics
   - I/O Layer exports data if checkpoint interval reached
   
3. **Finalization**: 
   - Export final simulation data
   - Save final checkpoint
   - Display final metrics

## Components and Interfaces

### Simulation_Engine

The main orchestrator that manages the simulation lifecycle.

**Interface**:
```python
class SimulationEngine:
    def __init__(self, config: SimulationConfig):
        """Initialize engine with configuration"""
        
    def initialize_state(self, initial_conditions: InitialConditions) -> SimulationState:
        """Set up initial fluid state"""
        
    def step(self) -> SimulationState:
        """Advance simulation by one timestep"""
        
    def run(self, num_steps: int) -> List[SimulationState]:
        """Run simulation for specified number of steps"""
        
    def save_checkpoint(self, path: str) -> None:
        """Save current state to disk"""
        
    def load_checkpoint(self, path: str) -> SimulationState:
        """Load state from disk"""
        
    def export(self, format: ExportFormat, path: str) -> None:
        """Export simulation data in specified format"""
```

**Responsibilities**:
- Manage simulation loop and timestep progression
- Coordinate between AI_Model, Physics_Solver, and Hybrid_Predictor
- Handle configuration and state management
- Trigger checkpoints and exports
- Implement error recovery strategies

### AI_Model

Neural network component that predicts fluid evolution.

**Interface**:
```python
class AIModel:
    def __init__(self, model_path: str, device: str):
        """Load trained model onto specified device (CPU/GPU)"""
        
    def predict(self, current_state: SimulationState) -> SimulationState:
        """Predict next simulation state"""
        
    def train(self, training_data: List[Tuple[SimulationState, SimulationState]]) -> None:
        """Train model on state transition pairs"""
        
    def save_model(self, path: str) -> None:
        """Save model weights"""
        
    def load_model(self, path: str) -> None:
        """Load model weights"""
```

**Architecture Details**:
- 3D U-Net with 5 encoder/decoder levels
- Input: 4 channels (velocity_x, velocity_y, velocity_z, density)
- Output: 4 channels (predicted velocity and density at next timestep)
- Convolutional LSTM layers for temporal coherence
- Batch normalization and ReLU activations
- Skip connections between encoder and decoder levels

**Performance Requirements**:
- Inference time: < 100ms for 128x128x128 grid (Requirement 2.4)
- GPU acceleration required for meeting performance targets
- Batch processing support for multiple timesteps

**Training Strategy**:
- Supervised learning on physics simulation data
- Loss function: Weighted MSE on velocity and density fields
- Data augmentation: rotation, scaling, noise injection
- Progressive training: start with low resolution, increase gradually
- Support for incremental training with new data (Requirement 2.5)

### Physics_Solver

Traditional CFD solver implementing Navier-Stokes equations.

**Interface**:
```python
class PhysicsSolver:
    def __init__(self, config: PhysicsConfig):
        """Initialize solver with physics parameters"""
        
    def solve(self, current_state: SimulationState, dt: float) -> SimulationState:
        """Compute next state using physics simulation"""
        
    def set_boundary_conditions(self, boundaries: BoundaryConditions) -> None:
        """Configure boundary conditions"""
        
    def apply_forces(self, forces: ForceField) -> None:
        """Apply external forces to simulation"""
```

**Implementation Details**:
- Semi-Lagrangian advection for velocity field
- Pressure projection to enforce incompressibility
- Vorticity confinement to preserve small-scale details
- GPU-accelerated using compute shaders or CUDA
- Adaptive timestep sizing based on CFL condition

### Hybrid_Predictor

Blends AI and physics predictions with adaptive weighting.

**Interface**:
```python
class HybridPredictor:
    def __init__(self, config: HybridConfig):
        """Initialize with blend configuration"""
        
    def blend(self, 
              ai_prediction: SimulationState, 
              physics_prediction: SimulationState,
              error_metric: float) -> SimulationState:
        """Blend predictions based on error and configuration"""
        
    def compute_blend_ratio(self, error_metric: float) -> float:
        """Compute adaptive blend ratio based on accuracy"""
```

**Blending Strategy**:
- Base blend ratio from configuration (user-specified AI contribution)
- Adaptive adjustment: increase physics contribution when error exceeds threshold
- Smooth transitions using exponential moving average to prevent oscillation
- Per-region blending: use physics in high-error regions, AI elsewhere

### Accuracy_Validator

Measures prediction accuracy and triggers corrections.

**Interface**:
```python
class AccuracyValidator:
    def __init__(self, config: ValidationConfig):
        """Initialize with accuracy thresholds"""
        
    def validate(self, 
                 ai_prediction: SimulationState,
                 physics_prediction: SimulationState) -> ValidationResult:
        """Compare predictions and compute error metrics"""
        
    def compute_error_metrics(self,
                             state1: SimulationState,
                             state2: SimulationState) -> ErrorMetrics:
        """Compute detailed error metrics"""
```

**Error Metrics**:
- L2 norm of velocity field difference
- L2 norm of density field difference
- Maximum pointwise error
- Energy conservation error
- Mass conservation error

### Visualization_Engine

Provides real-time preview and monitoring capabilities.

**Interface**:
```python
class VisualizationEngine:
    def __init__(self, config: VisualizationConfig):
        """Initialize visualization system"""
        
    def render_preview(self, state: SimulationState) -> None:
        """Render real-time preview of current simulation state"""
        
    def get_runtime_metrics(self) -> RuntimeMetrics:
        """Get current timestep, frame rate, and accuracy metrics"""
        
    def set_visualization_mode(self, mode: VisualizationMode) -> None:
        """Set visualization mode (velocity vectors, pressure contours, density volumes)"""
        
    def update_camera(self, camera: CameraTransform) -> None:
        """Update camera position and orientation for preview"""
        
    def show_accuracy_indicator(self, accuracy: float, threshold: float) -> None:
        """Display visual indicator when accuracy drops below threshold"""
```

**Responsibilities**:
- Render real-time preview of fluid simulation
- Display runtime metrics (timestep, frame rate, accuracy)
- Support multiple visualization modes for different field types
- Handle interactive camera control
- Provide visual feedback for accuracy issues

**Note**: While the visualization interface is defined here, the actual rendering implementation is UI-specific and not covered by automated correctness properties. The queryable metrics (Property 27) ensure that the underlying data is available for visualization.

## Data Models

### SimulationState

Complete representation of fluid at a timestep.

```python
@dataclass
class SimulationState:
    timestep: int
    time: float
    velocity_field: VDBGrid  # 3D vector field
    pressure_field: VDBGrid  # 3D scalar field
    density_field: VDBGrid   # 3D scalar field
    boundary_conditions: BoundaryConditions
    metadata: Dict[str, Any]
```

### SimulationConfig

Configuration parameters for the simulation.

```python
@dataclass
class SimulationConfig:
    # Grid parameters
    resolution: Tuple[int, int, int]  # Grid dimensions
    domain_size: Tuple[float, float, float]  # Physical size
    
    # Temporal parameters
    timestep: float
    num_steps: int
    
    # Hybrid parameters
    ai_blend_ratio: float  # 0.0 = pure physics, 1.0 = pure AI
    accuracy_threshold: float
    adaptive_blending: bool
    
    # Performance parameters
    use_gpu: bool
    physics_frequency: int  # Run physics every N steps
    checkpoint_interval: int
    
    # Physics parameters
    viscosity: float
    gravity: Tuple[float, float, float]
    
    # Validation parameters
    validation_enabled: bool  # Run physics in parallel for validation (Requirement 3.5)
    log_accuracy_metrics: bool  # Log metrics each timestep (Requirement 3.4)
```

### BoundaryConditions

Defines boundary behavior for the simulation domain.

```python
@dataclass
class BoundaryConditions:
    solid_boundaries: List[GeometryObject]  # Obstacle geometry
    inflow_regions: List[InflowBoundary]
    outflow_regions: List[OutflowBoundary]
    
@dataclass
class InflowBoundary:
    region: BoundingBox
    velocity: Tuple[float, float, float]
    density: float
    
@dataclass
class OutflowBoundary:
    region: BoundingBox
```

### ExportFormat

Supported export formats for CGI integration.

```python
class ExportFormat(Enum):
    VDB = "vdb"
    ALEMBIC = "abc"
    
@dataclass
class ExportOptions:
    format: ExportFormat
    include_velocity: bool
    include_pressure: bool
    include_density: bool
    include_metadata: bool
    compression: bool
```

### RuntimeMetrics

Real-time monitoring data for visualization.

```python
@dataclass
class RuntimeMetrics:
    current_timestep: int
    elapsed_time: float
    frame_rate: float  # Timesteps per second
    accuracy_metrics: ErrorMetrics
    memory_usage: float  # GB
    gpu_utilization: float  # Percentage
```

### VisualizationMode

Visualization rendering modes.

```python
class VisualizationMode(Enum):
    VELOCITY_VECTORS = "velocity_vectors"
    PRESSURE_CONTOURS = "pressure_contours"
    DENSITY_VOLUME = "density_volume"
    COMBINED = "combined"
```

### CameraTransform

Camera position and orientation for preview rendering.

```python
@dataclass
class CameraTransform:
    position: Tuple[float, float, float]
    look_at: Tuple[float, float, float]
    up_vector: Tuple[float, float, float]
    field_of_view: float  # Degrees
```



## Correctness Properties

A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.

### Property 1: Component Integration

*For any* initialized simulation engine, both the AI_Model and Physics_Solver components should be accessible and functional.

**Validates: Requirements 1.1**

### Property 2: Hybrid Prediction Combination

*For any* simulation timestep computation, the hybrid predictor should receive and combine predictions from both the AI_Model and Physics_Solver, producing an output that incorporates both sources.

**Validates: Requirements 1.2**

### Property 3: Blend Ratio Interpolation

*For any* simulation state and blend ratio α ∈ [0,1], the hybrid predictor's output should interpolate between pure physics prediction (α=0) and pure AI prediction (α=1), such that the output moves continuously from physics toward AI as α increases.

**Validates: Requirements 1.3**

### Property 4: Adaptive Blending Response

*For any* simulation configuration, when high accuracy is required or when accuracy drops below the configured threshold, the physics solver contribution should increase; when fast preview is required, the AI model contribution should increase.

**Validates: Requirements 1.4, 1.5, 3.2**

### Property 5: AI Model State Transformation

*For any* valid simulation state containing velocity, pressure, and density fields, the AI model should accept it as input and produce a valid output state containing the same field types with matching grid dimensions.

**Validates: Requirements 2.1, 2.3**

### Property 6: Training Improvement

*For any* AI model and training dataset, after training on the dataset, the model's prediction error on a held-out validation set should be lower than or equal to the error before training.

**Validates: Requirements 2.2**

### Property 7: Incremental Training Preservation

*For any* trained AI model, after incremental training with new simulation data, the model should maintain or improve its accuracy on previously learned patterns while learning new ones.

**Validates: Requirements 2.5**

### Property 8: Error Metric Completeness

*For any* pair of simulation states (AI prediction and physics prediction), the accuracy validator should produce error metrics for velocity, pressure, and density fields, with each metric being a non-negative real number.

**Validates: Requirements 3.1, 3.3**

### Property 9: Accuracy Logging

*For any* simulation run, the logged output should contain accuracy metrics for each timestep that was executed.

**Validates: Requirements 3.4**

### Property 10: State Serialization Round-Trip

*For any* simulation state, saving it to disk and then loading it back should produce a state that is equivalent to the original (same field values, same configuration, same metadata).

**Validates: Requirements 4.1, 4.2, 4.3, 4.4**

### Property 11: Checkpoint Interval Adherence

*For any* simulation with checkpoint interval N > 0, checkpoints should be created at timesteps that are multiples of N (timesteps 0, N, 2N, 3N, ...).

**Validates: Requirements 4.5**

### Property 12: Memory Adaptation

*For any* simulation that encounters memory constraints, the system should either reduce grid resolution, reduce batch size, or fall back to CPU computation, and continue execution without crashing.

**Validates: Requirements 5.5, 9.1**

### Property 13: Export Format Support

*For any* simulation state, the system should be able to export it to both VDB and Alembic formats successfully.

**Validates: Requirements 6.1, 6.2**

### Property 14: Export Field Completeness

*For any* simulation state exported to VDB or Alembic format, the exported file should contain velocity, pressure, and density fields, plus metadata including timestep, accuracy metrics, and simulation parameters.

**Validates: Requirements 6.3, 6.5**

### Property 15: Frame Sequence Export

*For any* simulation with N timesteps, exporting as a frame-by-frame animation sequence should produce N separate files, each corresponding to one timestep in temporal order.

**Validates: Requirements 6.4**

### Property 16: Valid Configuration Acceptance

*For any* valid configuration (grid resolution > 0 in all dimensions, blend ratio ∈ [0,1], timestep > 0, accuracy threshold > 0), the simulation engine should accept it and initialize successfully.

**Validates: Requirements 7.1, 7.2, 7.3, 7.4**

### Property 17: Invalid Configuration Rejection

*For any* invalid configuration (negative values, out-of-range blend ratio, zero or negative dimensions), the simulation engine should reject it with a descriptive error message that identifies the specific invalid parameter.

**Validates: Requirements 7.5**

### Property 18: Solid Boundary Enforcement

*For any* simulation with solid boundary geometry, fluid velocity at boundary cells should satisfy the no-slip condition (zero velocity) or match the boundary velocity for moving obstacles.

**Validates: Requirements 8.1**

### Property 19: Inflow Mass Addition

*For any* simulation with active inflow boundary conditions, the total fluid mass in the domain should increase over time proportional to the inflow rate.

**Validates: Requirements 8.2**

### Property 20: Outflow Mass Removal

*For any* simulation with outflow boundary conditions, fluid that reaches the outflow region should be removed from the domain, preventing mass accumulation at boundaries.

**Validates: Requirements 8.3**

### Property 21: Gravity Application

*For any* simulation with gravity enabled, fluid velocity in the gravity direction should increase over time in regions without other constraining forces (free fall behavior).

**Validates: Requirements 8.4**

### Property 22: Dynamic Boundary Updates

*For any* simulation where boundary conditions change at timestep T, the simulation behavior at timestep T+1 should reflect the new boundary conditions.

**Validates: Requirements 8.5**

### Property 23: AI Failure Fallback

*For any* simulation where the AI model fails to produce a prediction, the system should continue execution using only the physics solver without data loss or simulation interruption.

**Validates: Requirements 9.2**

### Property 24: Instability Recovery

*For any* simulation that detects numerical instability (NaN values, infinite values, or divergence), the system should reduce the timestep size and retry the computation from the last stable state.

**Validates: Requirements 9.3**

### Property 25: Pre-Operation Checkpointing

*For any* simulation performing a potentially unstable operation (large timestep, high Reynolds number, sudden boundary changes), a checkpoint should be created immediately before the operation.

**Validates: Requirements 9.4**

### Property 26: Error State Preservation

*For any* simulation that encounters an unrecoverable error, the current simulation state should be saved to disk before the system terminates.

**Validates: Requirements 9.5**

### Property 27: Runtime Metrics Availability

*For any* running simulation, the current timestep number, frame rate, and most recent accuracy metrics should be queryable at any point during execution.

**Validates: Requirements 10.2**

## Error Handling

The system implements a layered error handling strategy:

### Recoverable Errors

1. **GPU Memory Exhaustion**:
   - Monitor GPU memory usage during execution
   - When GPU memory is exhausted:
     - First attempt: Fall back to CPU computation
     - Second attempt: Reduce grid resolution by factor of 2
     - Third attempt: Reduce batch size for AI inference
   - Log all fallback actions for user awareness
   - Continue simulation without interruption

2. **AI Model Inference Failure**:
   - Catch exceptions during AI prediction
   - Log warning with error details
   - Fall back to physics-only mode for affected timesteps
   - Continue simulation without interruption

3. **Numerical Instability**:
   - Detect NaN or Inf values in simulation fields
   - Restore last stable checkpoint
   - Reduce timestep by factor of 2
   - Retry computation with smaller timestep
   - If instability persists after 3 retries, treat as unrecoverable

4. **Memory Constraints**:
   - Monitor GPU/CPU memory usage
   - When usage exceeds 90%, trigger adaptation:
     - First attempt: Reduce batch size for AI inference
     - Second attempt: Reduce grid resolution by factor of 2
     - Third attempt: Fall back to CPU computation
   - Log all adaptations for user awareness

5. **Boundary Condition Conflicts**:
   - Detect overlapping boundary regions
   - Apply priority: solid > inflow > outflow
   - Log warning about conflict resolution
   - Continue with resolved boundaries

### Unrecoverable Errors

1. **Invalid Model File**:
   - Fail during initialization
   - Provide clear error message with file path
   - Suggest model training or download

2. **Corrupted Checkpoint**:
   - Fail during load operation
   - Provide error message with checkpoint path
   - Suggest using earlier checkpoint

3. **Persistent Numerical Instability**:
   - After 3 retry attempts fail
   - Save current state to emergency checkpoint
   - Terminate with error message
   - Suggest reducing timestep or checking initial conditions

### Error Reporting

All errors include:
- Error type and severity level
- Timestep at which error occurred
- Relevant parameter values
- Suggested remediation steps
- Stack trace for debugging (in debug mode)

## Testing Strategy

The testing strategy employs both unit tests and property-based tests to ensure comprehensive coverage of the system's behavior.

### Unit Testing

Unit tests focus on specific examples, edge cases, and integration points:

1. **Component Integration Tests**:
   - Test that Simulation_Engine correctly initializes all components
   - Test that Hybrid_Predictor receives predictions from both AI and physics
   - Test that Accuracy_Validator correctly compares predictions

2. **Edge Case Tests**:
   - Empty simulation domain (no fluid)
   - Single-cell simulation
   - Extremely high/low viscosity values
   - Zero timestep handling
   - Boundary-only domains (no interior cells)

3. **Error Condition Tests**:
   - Invalid configuration parameters
   - Missing model files
   - Corrupted checkpoint files
   - Out-of-memory scenarios (mocked)
   - AI model returning NaN values

4. **Format Compatibility Tests**:
   - VDB export produces valid files readable by OpenVDB
   - Alembic export produces valid files readable by standard tools
   - Checkpoint files are forward-compatible across versions

### Property-Based Testing

Property-based tests verify universal properties across randomized inputs. Each test should run a minimum of 100 iterations to ensure comprehensive coverage.

**Testing Library**: Use Hypothesis (Python), fast-check (TypeScript), or QuickCheck (Haskell) depending on implementation language.

**Test Configuration**:
- Minimum 100 iterations per property test
- Generate random simulation states with varying:
  - Grid resolutions (8³ to 128³)
  - Field values (velocity, pressure, density)
  - Boundary conditions
  - Configuration parameters
- Use shrinking to find minimal failing examples

**Property Test Implementation**:

Each correctness property from the design document should be implemented as a property-based test with the following tag format:

```python
# Feature: ai-fluid-simulation, Property 1: Component Integration
def test_component_integration(engine):
    ...

# Feature: ai-fluid-simulation, Property 10: State Serialization Round-Trip
def test_state_serialization_roundtrip(state):
    ...
```

**Key Properties to Test**:

1. **Component Integration** (Property 1):
   - Verify AI_Model and Physics_Solver are initialized and accessible

2. **Hybrid Prediction Combination** (Property 2):
   - Generate random simulation states
   - Verify hybrid predictor receives predictions from both models

3. **Blend Ratio Interpolation** (Property 3):
   - Generate random simulation states
   - Generate random blend ratios α ∈ [0,1]
   - Verify output interpolates between AI and physics predictions

4. **Adaptive Blending Response** (Property 4):
   - Generate scenarios with varying accuracy requirements
   - Verify physics contribution increases for high accuracy
   - Verify AI contribution increases for fast preview

5. **AI Model State Transformation** (Property 5):
   - Generate random simulation states with all field types
   - Verify AI model produces valid output with matching dimensions

6. **Training Improvement** (Property 6):
   - Generate training datasets
   - Verify prediction error decreases after training

7. **Incremental Training Preservation** (Property 7):
   - Train model, then incrementally train with new data
   - Verify accuracy maintained on old data while learning new patterns

8. **Error Metric Completeness** (Property 8):
   - Generate pairs of simulation states
   - Verify error metrics computed for all field types

9. **Accuracy Logging** (Property 9):
   - Run simulations with various configurations
   - Verify logs contain accuracy metrics for each timestep

10. **State Serialization Round-Trip** (Property 10):
    - Generate random simulation states
    - Save to temporary file
    - Load from file
    - Verify loaded state equals original state

11. **Checkpoint Interval Adherence** (Property 11):
    - Generate random checkpoint intervals
    - Run simulations
    - Verify checkpoints created at correct timesteps

12. **Memory Adaptation** (Property 12):
    - Simulate memory constraints
    - Verify system adapts (reduces resolution/batch size/falls back to CPU)

13. **Export Format Support** (Property 13):
    - Generate random simulation states
    - Verify successful export to both VDB and Alembic

14. **Export Field Completeness** (Property 14):
    - Export simulation states
    - Verify exported files contain all required fields and metadata

15. **Frame Sequence Export** (Property 15):
    - Generate N-timestep simulations
    - Export as sequence
    - Verify N files produced in correct order

16. **Valid Configuration Acceptance** (Property 16):
    - Generate random valid configurations
    - Verify acceptance and successful initialization

17. **Invalid Configuration Rejection** (Property 17):
    - Generate random invalid configurations
    - Verify rejection with descriptive error messages

18. **Solid Boundary Enforcement** (Property 18):
    - Generate random boundary geometries
    - Run simulations
    - Verify velocity constraints at boundaries

19. **Inflow Mass Addition** (Property 19):
    - Generate inflow boundary conditions
    - Run simulations
    - Verify mass increases over time

20. **Outflow Mass Removal** (Property 20):
    - Generate outflow boundary conditions
    - Run simulations
    - Verify mass removed at outflow regions

21. **Gravity Application** (Property 21):
    - Generate simulations with gravity
    - Verify velocity increases in gravity direction

22. **Dynamic Boundary Updates** (Property 22):
    - Change boundaries during simulation
    - Verify behavior reflects changes in next timestep

23. **AI Failure Fallback** (Property 23):
    - Inject AI model failures
    - Verify physics-only continuation without data loss

24. **Instability Recovery** (Property 24):
    - Inject numerical instability
    - Verify timestep reduction and retry from stable state

25. **Pre-Operation Checkpointing** (Property 25):
    - Perform potentially unstable operations
    - Verify checkpoint exists before operation

26. **Error State Preservation** (Property 26):
    - Trigger unrecoverable errors
    - Verify state saved before termination

27. **Runtime Metrics Availability** (Property 27):
    - Run simulations
    - Query metrics at various points
    - Verify timestep, frame rate, and accuracy metrics available

### Test Data Generation

**Simulation State Generators**:
- Random velocity fields (divergence-free for physical validity)
- Random density fields (non-negative values)
- Random pressure fields (smooth gradients)
- Random boundary geometries (convex obstacles)

**Configuration Generators**:
- Valid configurations: all parameters within acceptable ranges
- Invalid configurations: systematic violation of each constraint
- Edge configurations: boundary values (minimum resolution, maximum blend ratio)

### Integration Testing

Integration tests verify end-to-end workflows:

1. **Complete Simulation Workflow**:
   - Initialize → Run 100 steps → Export → Verify output files

2. **Checkpoint Recovery Workflow**:
   - Run 50 steps → Save checkpoint → Load checkpoint → Continue 50 steps
   - Verify continuity across checkpoint boundary

3. **Adaptive Blending Workflow**:
   - Start with high AI ratio → Inject high error → Verify physics ratio increases

4. **Training Workflow**:
   - Generate training data → Train model → Verify improved accuracy

### Performance Testing

While not correctness properties, performance tests validate requirements:

1. **Speedup Benchmarks** (Requirements 5.1, 5.2):
   - Measure pure physics simulation time (baseline)
   - Measure hybrid simulation time at 50% AI blend ratio
   - Verify at least 2x speedup compared to baseline
   - Measure hybrid simulation time at 80% AI blend ratio
   - Verify at least 5x speedup compared to baseline

2. **Inference Latency** (Requirement 2.4):
   - Measure AI model inference time for 128³ grid
   - Verify < 100ms requirement
   - Test across multiple runs to account for variance

3. **GPU Acceleration** (Requirement 5.3):
   - Verify GPU is utilized for AI inference
   - Verify GPU is utilized for physics computation
   - Monitor GPU utilization during simulation

4. **Parallel Processing** (Requirement 5.4):
   - Verify multiple timesteps processed in parallel where possible
   - Measure parallelization efficiency

5. **Memory Usage** (Requirement 5.5):
   - Monitor peak memory usage during simulation
   - Verify adaptive resolution reduction under constraints
   - Test memory adaptation triggers correctly

### Continuous Testing

- Run unit tests on every commit
- Run property tests nightly (due to longer execution time)
- Run integration tests before releases
- Run performance tests weekly to detect regressions
