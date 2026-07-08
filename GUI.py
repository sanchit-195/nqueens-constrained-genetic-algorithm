"""
N-Queens Solver with Custom Constraints — Genetic Algorithm
Advanced GUI Version with Fixed Chessboard Display
===========================================================
"""
import pyqtgraph as pg

# Force software rendering (no OpenGL) to avoid DLL load issues
pg.setConfigOption('useOpenGL', False)

# Now import the rest
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import numpy as np
import sys
import random
import time
from typing import Optional, List, Tuple, Set
from dataclasses import dataclass, field
from enum import Enum
from collections import deque
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

# ─────────────────────────────────────────────────────────────
#  Data Structures
# ─────────────────────────────────────────────────────────────

class SolutionStatus(Enum):
    SOLVED = "✓ Solved"
    PARTIAL = "⟳ Optimizing"
    NO_SOLUTION = "✗ No Solution"
    RUNNING = "▶ Running"
    STOPPED = "⏹ Stopped"

@dataclass
class Constraints:
    forbidden: Set[Tuple[int, int]] = field(default_factory=set)
    pinned_rows: dict = field(default_factory=dict)
    pinned_cols: dict = field(default_factory=dict)
    region: Set[Tuple[int, int]] = field(default_factory=set)
    
    def forbid(self, row: int, col: int):
        self.forbidden.add((row, col))
        return self
    
    def pin_row(self, row: int, col: int):
        self.pinned_rows[row] = col
        return self
    
    def pin_col(self, col: int, row: int):
        self.pinned_cols[col] = row
        return self
    
    def add_region(self, cells: List[Tuple[int, int]]):
        self.region.update(cells)
        return self
    
    def validate(self, n: int) -> List[str]:
        errors = []
        col_map = {}
        
        for r, c in self.pinned_rows.items():
            if c in col_map and col_map[c] != r:
                errors.append(f"Conflicting pinned: row {r} and row {col_map[c]} both want column {c}")
            col_map[c] = r
        
        for c, r in self.pinned_cols.items():
            if c in col_map and col_map[c] != r:
                errors.append(f"Conflicting pinned: column {c} pinned to row {r} but also to row {col_map[c]}")
            col_map[c] = r
        
        # Check bounds
        for r, c in self.pinned_rows.items():
            if r >= n or c >= n:
                errors.append(f"Pinned row {r} or column {c} out of bounds for N={n}")
        
        for c, r in self.pinned_cols.items():
            if c >= n or r >= n:
                errors.append(f"Pinned column {c} or row {r} out of bounds for N={n}")
                
        for r, c in self.forbidden:
            if r >= n or c >= n:
                errors.append(f"Forbidden cell ({r},{c}) out of bounds for N={n}")
                
        return errors

# ─────────────────────────────────────────────────────────────
#  Enhanced Genetic Algorithm Solver
# ─────────────────────────────────────────────────────────────

class GASolver(QThread):
    progress_updated = pyqtSignal(int, int, int, float)
    solution_found = pyqtSignal(list, int, float)
    generation_updated = pyqtSignal(int, list, int)
    status_updated = pyqtSignal(SolutionStatus, str)
    
    def __init__(self, n: int = 8, constraints: Constraints = None,
                 pop_size: int = 200, mutation_rate: float = 0.15,
                 max_generations: int = 5000, max_solutions: int = 5):
        super().__init__()
        
        self.n = n
        self.constraints = constraints or Constraints()
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate
        self.max_generations = max_generations
        self.max_solutions = max_solutions
        
        self.best_chromosome = None
        self.best_fitness = -1
        self.generations_run = 0
        self.is_running = True
        
        self.cache = {}
        self.solutions = []
        self.fitness_history = []
        self.diversity_history = []
        
    def stop(self):
        self.is_running = False
        
    def _fitness(self, chrom: List[int]) -> int:
        """Calculate fitness - lower conflicts is better"""
        key = tuple(chrom)
        if key in self.cache:
            return self.cache[key]
        
        HARD = 1000  # High penalty for constraint violations
        conflicts = 0
        
        # Check diagonal conflicts
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if abs(chrom[i] - chrom[j]) == abs(i - j):
                    conflicts += 1
        
        penalty = 0
        
        # Apply constraints
        for r in range(self.n):
            if (r, chrom[r]) in self.constraints.forbidden:
                penalty += HARD
                
        for r, c in self.constraints.pinned_rows.items():
            if chrom[r] != c:
                penalty += HARD
                
        for c, r in self.constraints.pinned_cols.items():
            if chrom[r] != c:
                penalty += HARD
                
        if self.constraints.region:
            region_count = sum(1 for r in range(self.n) if (r, chrom[r]) in self.constraints.region)
            if region_count == 0:
                penalty += HARD
        
        # Fitness: we want to minimize conflicts + penalty
        fitness_val = -(conflicts + penalty)
        self.cache[key] = fitness_val
        return fitness_val
    
    def _is_valid_solution(self, chrom: List[int]) -> bool:
        """Check if chromosome is a valid solution"""
        # Check diagonals
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if abs(chrom[i] - chrom[j]) == abs(i - j):
                    return False
        
        # Check constraints
        for r in range(self.n):
            if (r, chrom[r]) in self.constraints.forbidden:
                return False
                
        for r, c in self.constraints.pinned_rows.items():
            if chrom[r] != c:
                return False
                
        for c, r in self.constraints.pinned_cols.items():
            if chrom[r] != c:
                return False
        
        if self.constraints.region:
            if not any((r, chrom[r]) in self.constraints.region for r in range(self.n)):
                return False
                
        return True
    
    def _create_individual(self) -> List[int]:
        """Create a valid permutation with constraints"""
        individual = [-1] * self.n
        used_cols = set()
        
        # First, place pinned queens
        for row, col in self.constraints.pinned_rows.items():
            if 0 <= row < self.n and 0 <= col < self.n:
                individual[row] = col
                used_cols.add(col)
        
        for col, row in self.constraints.pinned_cols.items():
            if 0 <= row < self.n and 0 <= col < self.n and individual[row] == -1:
                individual[row] = col
                used_cols.add(col)
        
        # Fill remaining positions with unused columns
        available_cols = [c for c in range(self.n) if c not in used_cols]
        random.shuffle(available_cols)
        
        for i in range(self.n):
            if individual[i] == -1:
                if available_cols:
                    individual[i] = available_cols.pop()
                else:
                    individual[i] = random.randint(0, self.n - 1)
        
        return individual
    
    def _crossover(self, parent1: List[int], parent2: List[int]) -> List[int]:
        """Order crossover (OX1)"""
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [-1] * size
        child[start:end] = parent1[start:end]
        
        # Fill remaining positions from parent2
        pos = 0
        for i in range(size):
            if child[i] == -1:
                while parent2[pos] in child:
                    pos += 1
                child[i] = parent2[pos]
                pos += 1
        
        return child
    
    def _mutate(self, individual: List[int], rate: float) -> List[int]:
        """Swap mutation"""
        if random.random() > rate:
            return individual
            
        mutated = individual[:]
        i, j = random.sample(range(self.n), 2)
        
        # Don't swap pinned positions
        pinned_rows = set(self.constraints.pinned_rows.keys())
        pinned_cols = set(self.constraints.pinned_cols.values())
        
        if i not in pinned_rows and j not in pinned_rows:
            mutated[i], mutated[j] = mutated[j], mutated[i]
        
        return mutated
    
    def _calculate_diversity(self, population: List[List[int]]) -> float:
        """Calculate population diversity"""
        if len(population) < 2:
            return 0.0
            
        sample_size = min(20, len(population))
        total_distance = 0
        count = 0
        
        for i in range(sample_size):
            for j in range(i + 1, sample_size):
                distance = sum(1 for a, b in zip(population[i], population[j]) if a != b)
                total_distance += distance / self.n
                count += 1
        
        return total_distance / count if count > 0 else 0.0
    
    def run(self):
        """Main GA loop"""
        # Initialize population
        population = [self._create_individual() for _ in range(self.pop_size)]
        
        best_fitness = float('-inf')
        stagnant_generations = 0
        start_time = time.time()
        
        for generation in range(1, self.max_generations + 1):
            if not self.is_running:
                self.status_updated.emit(SolutionStatus.STOPPED, "Stopped by user")
                break
            
            # Evaluate fitness
            fitness_scores = [self._fitness(ind) for ind in population]
            
            # Track best
            current_best_fitness = max(fitness_scores)
            best_idx = fitness_scores.index(current_best_fitness)
            
            if current_best_fitness > best_fitness:
                best_fitness = current_best_fitness
                self.best_chromosome = population[best_idx][:]
                stagnant_generations = 0
                
                # Check if we found a solution
                if self._is_valid_solution(self.best_chromosome):
                    if self.best_chromosome not in self.solutions:
                        self.solutions.append(self.best_chromosome[:])
                        elapsed = time.time() - start_time
                        self.solution_found.emit(self.best_chromosome[:], generation, elapsed)
                        
                        if len(self.solutions) >= self.max_solutions:
                            self.status_updated.emit(SolutionStatus.SOLVED, 
                                                    f"Found {len(self.solutions)} solutions")
                            break
            else:
                stagnant_generations += 1
            
            # Update history
            self.fitness_history.append(-best_fitness)  # Convert to positive for display
            diversity = self._calculate_diversity(population)
            self.diversity_history.append(diversity)
            
            # Selection (Tournament)
            new_population = []
            tournament_size = 3
            
            while len(new_population) < self.pop_size:
                # Select parents
                tournament1 = random.sample(list(zip(population, fitness_scores)), tournament_size)
                parent1 = max(tournament1, key=lambda x: x[1])[0]
                
                tournament2 = random.sample(list(zip(population, fitness_scores)), tournament_size)
                parent2 = max(tournament2, key=lambda x: x[1])[0]
                
                # Crossover
                child = self._crossover(parent1, parent2)
                
                # Mutation
                mutation_rate = self.mutation_rate
                if stagnant_generations > 50:
                    mutation_rate = min(0.5, mutation_rate * 1.1)
                child = self._mutate(child, mutation_rate)
                
                new_population.append(child)
            
            population = new_population
            
            # Update progress
            elapsed = time.time() - start_time
            self.progress_updated.emit(generation, -best_fitness, 0, elapsed)
            
            # Update visualization every few generations
            if generation % 10 == 0 or current_best_fitness > best_fitness:
                self.generation_updated.emit(generation, [self.best_chromosome], -best_fitness)
            
            self.msleep(10)
        
        # Final status
        if not self.solutions and self.is_running:
            if self.best_chromosome and self._is_valid_solution(self.best_chromosome):
                self.solution_found.emit(self.best_chromosome, self.generations_run, time.time() - start_time)
            else:
                self.status_updated.emit(SolutionStatus.NO_SOLUTION, "No solution found")

# ─────────────────────────────────────────────────────────────
#  Custom Graphics Scene for Chessboard
# ─────────────────────────────────────────────────────────────

class ChessboardScene(QGraphicsScene):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.n = 8
        self.queens = []
        self.constraints = Constraints()
        self.cell_size = 60
        
    def set_board(self, n: int, queens: List[int], constraints: Constraints = None):
        self.n = n
        self.queens = queens if queens else [-1] * n
        if constraints:
            self.constraints = constraints
        self.update_board()
        
    def update_board(self):
        self.clear()
        
        # Calculate board size
        board_width = self.n * self.cell_size
        board_height = self.n * self.cell_size
        self.setSceneRect(0, 0, board_width, board_height)
        
        # Draw chessboard squares
        for row in range(self.n):
            for col in range(self.n):
                # Determine square color
                if (row + col) % 2 == 0:
                    color = QColor(240, 217, 181)  # Light brown
                else:
                    color = QColor(181, 136, 99)   # Dark brown
                
                rect = QGraphicsRectItem(col * self.cell_size, row * self.cell_size,
                                        self.cell_size, self.cell_size)
                rect.setBrush(QBrush(color))
                rect.setPen(QPen(Qt.GlobalColor.black, 1))
                self.addItem(rect)
                
                # Draw constraint highlights
                if (row, col) in self.constraints.forbidden:
                    # Red overlay for forbidden cells
                    overlay = QGraphicsRectItem(col * self.cell_size, row * self.cell_size,
                                               self.cell_size, self.cell_size)
                    overlay.setBrush(QBrush(QColor(255, 0, 0, 120)))
                    overlay.setPen(QPen(Qt.GlobalColor.red, 2))
                    self.addItem(overlay)
                    
                    # Add X mark
                    x_size = self.cell_size * 0.3
                    line1 = QGraphicsLineItem(col * self.cell_size + self.cell_size/2 - x_size,
                                             row * self.cell_size + self.cell_size/2 - x_size,
                                             col * self.cell_size + self.cell_size/2 + x_size,
                                             row * self.cell_size + self.cell_size/2 + x_size)
                    line1.setPen(QPen(Qt.GlobalColor.red, 3))
                    line2 = QGraphicsLineItem(col * self.cell_size + self.cell_size/2 - x_size,
                                             row * self.cell_size + self.cell_size/2 + x_size,
                                             col * self.cell_size + self.cell_size/2 + x_size,
                                             row * self.cell_size + self.cell_size/2 - x_size)
                    line2.setPen(QPen(Qt.GlobalColor.red, 3))
                    self.addItem(line1)
                    self.addItem(line2)
                
                # Draw pinned row highlight
                if row in self.constraints.pinned_rows:
                    if self.constraints.pinned_rows[row] == col:
                        border = QGraphicsRectItem(col * self.cell_size, row * self.cell_size,
                                                  self.cell_size, self.cell_size)
                        border.setPen(QPen(QColor(0, 255, 0), 4))
                        self.addItem(border)
                
                # Draw pinned column highlight
                if col in self.constraints.pinned_cols:
                    if self.constraints.pinned_cols[col] == row:
                        border = QGraphicsRectItem(col * self.cell_size, row * self.cell_size,
                                                  self.cell_size, self.cell_size)
                        border.setPen(QPen(QColor(0, 255, 255), 4))
                        self.addItem(border)
        
        # Draw queens
        for row, col in enumerate(self.queens):
            if 0 <= col < self.n:
                # Calculate queen position
                x = col * self.cell_size
                y = row * self.cell_size
                
                # Draw queen background circle
                circle_size = self.cell_size - 10
                queen_circle = QGraphicsEllipseItem(x + 5, y + 5, circle_size, circle_size)
                queen_circle.setBrush(QBrush(QColor(255, 20, 147, 220)))
                queen_circle.setPen(QPen(Qt.GlobalColor.white, 2))
                self.addItem(queen_circle)
                
                # Draw queen symbol
                queen_text = QGraphicsTextItem("♕")
                font_size = self.cell_size // 2
                queen_text.setFont(QFont("Segoe UI", font_size))
                queen_text.setDefaultTextColor(QColor(255, 255, 255))
                
                # Center the text
                text_width = queen_text.boundingRect().width()
                text_height = queen_text.boundingRect().height()
                queen_text.setPos(x + (self.cell_size - text_width) / 2,
                                 y + (self.cell_size - text_height) / 2 - 5)
                self.addItem(queen_text)
        
        # Add coordinate labels for larger boards
        if self.n > 10:
            font = QFont("Arial", 8)
            for row in range(self.n):
                row_label = QGraphicsTextItem(str(row))
                row_label.setFont(font)
                row_label.setDefaultTextColor(QColor(255, 255, 255))
                row_label.setPos(-20, row * self.cell_size + self.cell_size/2 - 5)
                self.addItem(row_label)
            
            for col in range(self.n):
                col_label = QGraphicsTextItem(str(col))
                col_label.setFont(font)
                col_label.setDefaultTextColor(QColor(255, 255, 255))
                col_label.setPos(col * self.cell_size + self.cell_size/2 - 5, -20)
                self.addItem(col_label)

# ─────────────────────────────────────────────────────────────
#  Main GUI Window
# ─────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.solver = None
        self.constraints = Constraints()
        self.current_n = 8
        self.solutions = []
        self.is_fullscreen = False
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("N-Queens Genetic Algorithm Solver - Advanced Edition")
        self.setGeometry(100, 100, 1400, 800)
        
        # Set style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
            }
            QWidget {
                font-family: 'Segoe UI', Arial;
                font-size: 10pt;
            }
            QLabel {
                color: #ffffff;
            }
            QPushButton {
                background-color: #4a4a4a;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QPushButton:pressed {
                background-color: #3a3a3a;
            }
            QPushButton:disabled {
                background-color: #2a2a2a;
                color: #6a6a6a;
            }
            QGroupBox {
                color: white;
                border: 1px solid #5a5a5a;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #3a3a3a;
                color: white;
                border: 1px solid #5a5a5a;
                border-radius: 3px;
                padding: 4px;
            }
            QListWidget {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #5a5a5a;
                border-radius: 3px;
            }
        """)
        
        # Create menu bar
        menubar = self.menuBar()
        menubar.setStyleSheet("background-color: #3a3a3a; color: white;")
        
        view_menu = menubar.addMenu("View")
        
        fullscreen_action = QAction("Full Screen (F11)", self)
        fullscreen_action.setShortcut(QKeySequence("F11"))
        fullscreen_action.triggered.connect(self.toggle_fullscreen)
        view_menu.addAction(fullscreen_action)
        
        reset_action = QAction("Reset View (Esc)", self)
        reset_action.setShortcut(QKeySequence("Esc"))
        reset_action.triggered.connect(self.reset_view)
        view_menu.addAction(reset_action)
        
        help_menu = menubar.addMenu("Help")
        about_action = QAction("About", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
        
        # Main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Left panel
        left_panel = QWidget()
        left_panel.setFixedWidth(450)
        left_layout = QVBoxLayout(left_panel)
        
        # Control group
        control_group = QGroupBox("Controls")
        control_layout = QVBoxLayout()
        
        n_layout = QHBoxLayout()
        n_layout.addWidget(QLabel("Board Size (N):"))
        self.n_spin = QSpinBox()
        self.n_spin.setRange(4, 20)
        self.n_spin.setValue(8)
        self.n_spin.valueChanged.connect(self.update_n)
        n_layout.addWidget(self.n_spin)
        n_layout.addStretch()
        control_layout.addLayout(n_layout)
        
        params_layout = QGridLayout()
        params_layout.addWidget(QLabel("Population Size:"), 0, 0)
        self.pop_size_spin = QSpinBox()
        self.pop_size_spin.setRange(50, 1000)
        self.pop_size_spin.setValue(200)
        params_layout.addWidget(self.pop_size_spin, 0, 1)
        
        params_layout.addWidget(QLabel("Mutation Rate:"), 1, 0)
        self.mutation_spin = QDoubleSpinBox()
        self.mutation_spin.setRange(0.01, 0.5)
        self.mutation_spin.setSingleStep(0.01)
        self.mutation_spin.setValue(0.15)
        params_layout.addWidget(self.mutation_spin, 1, 1)
        
        params_layout.addWidget(QLabel("Max Generations:"), 2, 0)
        self.gen_spin = QSpinBox()
        self.gen_spin.setRange(100, 50000)
        self.gen_spin.setValue(5000)
        params_layout.addWidget(self.gen_spin, 2, 1)
        
        params_layout.addWidget(QLabel("Max Solutions:"), 3, 0)
        self.solutions_spin = QSpinBox()
        self.solutions_spin.setRange(1, 20)
        self.solutions_spin.setValue(5)
        params_layout.addWidget(self.solutions_spin, 3, 1)
        
        control_layout.addLayout(params_layout)
        
        button_layout = QHBoxLayout()
        self.start_btn = QPushButton("▶ Start")
        self.start_btn.clicked.connect(self.start_solver)
        self.start_btn.setStyleSheet("background-color: #2e7d32;")
        
        self.stop_btn = QPushButton("⏹ Stop")
        self.stop_btn.clicked.connect(self.stop_solver)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("background-color: #c62828;")
        
        self.clear_btn = QPushButton("🗑 Clear Constraints")
        self.clear_btn.clicked.connect(self.clear_constraints)
        
        button_layout.addWidget(self.start_btn)
        button_layout.addWidget(self.stop_btn)
        button_layout.addWidget(self.clear_btn)
        control_layout.addLayout(button_layout)
        
        control_group.setLayout(control_layout)
        left_layout.addWidget(control_group)
        
        # Constraint Editor
        constraint_group = QGroupBox("Constraints Editor")
        constraint_layout = QVBoxLayout()
        
        constraint_type_layout = QHBoxLayout()
        constraint_type_layout.addWidget(QLabel("Constraint Type:"))
        self.constraint_combo = QComboBox()
        self.constraint_combo.addItems(["Forbidden Cell", "Pinned Row", "Pinned Column"])
        constraint_type_layout.addWidget(self.constraint_combo)
        constraint_layout.addLayout(constraint_type_layout)
        
        add_layout = QHBoxLayout()
        self.row_spin = QSpinBox()
        self.row_spin.setRange(0, 19)
        self.col_spin = QSpinBox()
        self.col_spin.setRange(0, 19)
        add_layout.addWidget(QLabel("Row:"))
        add_layout.addWidget(self.row_spin)
        add_layout.addWidget(QLabel("Col:"))
        add_layout.addWidget(self.col_spin)
        
        self.add_btn = QPushButton("Add Constraint")
        self.add_btn.clicked.connect(self.add_constraint)
        add_layout.addWidget(self.add_btn)
        constraint_layout.addLayout(add_layout)
        
        self.constraint_list = QListWidget()
        self.constraint_list.setMaximumHeight(150)
        constraint_layout.addWidget(self.constraint_list)
        
        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.clicked.connect(self.remove_constraint)
        constraint_layout.addWidget(self.remove_btn)
        
        constraint_group.setLayout(constraint_layout)
        left_layout.addWidget(constraint_group)
        
        # Statistics
        stats_group = QGroupBox("Statistics")
        stats_layout = QVBoxLayout()
        
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("font-weight: bold; color: #4caf50;")
        stats_layout.addWidget(self.status_label)
        
        self.generation_label = QLabel("Generation: 0")
        stats_layout.addWidget(self.generation_label)
        
        self.fitness_label = QLabel("Conflicts: 0")
        stats_layout.addWidget(self.fitness_label)
        
        self.time_label = QLabel("Time: 0.00s")
        stats_layout.addWidget(self.time_label)
        
        self.solutions_label = QLabel("Solutions Found: 0")
        self.solutions_label.setStyleSheet("color: #ffd700;")
        stats_layout.addWidget(self.solutions_label)
        
        stats_group.setLayout(stats_layout)
        left_layout.addWidget(stats_group)
        
        # Solutions list
        solutions_group = QGroupBox("Found Solutions")
        solutions_layout = QVBoxLayout()
        
        self.solutions_list = QListWidget()
        self.solutions_list.setMaximumHeight(150)
        self.solutions_list.itemClicked.connect(self.display_solution)
        solutions_layout.addWidget(self.solutions_list)
        
        solutions_group.setLayout(solutions_layout)
        left_layout.addWidget(solutions_group)
        
        left_layout.addStretch()
        
        # Right panel - Chessboard
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Chessboard view
        self.scene = ChessboardScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setStyleSheet("border: 2px solid #5a5a5a; background-color: #1e1e1e;")
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        right_layout.addWidget(self.view)
        
        # Matplotlib plots
        self.figure = Figure(figsize=(8, 3), facecolor='#2b2b2b', dpi=100)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumHeight(250)
        right_layout.addWidget(self.canvas)
        
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
        
        # Initialize
        self.setup_plots()
        self.update_constraint_list()
        self.update_n(8)
        
        # Timer for updates
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_plots)
        self.update_timer.start(300)
    
    def toggle_fullscreen(self):
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
        else:
            self.showFullScreen()
            self.is_fullscreen = True
    
    def reset_view(self):
        if self.is_fullscreen:
            self.showNormal()
            self.is_fullscreen = False
    
    def show_about(self):
        QMessageBox.about(self, "About", """
        <h2>N-Queens Genetic Algorithm Solver</h2>
        <p>Solves N-Queens problem using Genetic Algorithm</p>
        <p><b>Features:</b></p>
        <ul>
        <li>Custom constraints (forbidden cells, pinned positions)</li>
        <li>Real-time visualization</li>
        <li>Multiple solutions finder</li>
        <li>Full screen support (F11)</li>
        </ul>
        """)
    
    def update_constraint_list(self):
        self.constraint_list.clear()
        for row, col in self.constraints.forbidden:
            self.constraint_list.addItem(f"🚫 Forbidden: ({row}, {col})")
        for row, col in self.constraints.pinned_rows.items():
            self.constraint_list.addItem(f"📌 Pinned Row {row} → Col {col}")
        for col, row in self.constraints.pinned_cols.items():
            self.constraint_list.addItem(f"📌 Pinned Col {col} → Row {row}")
        
        if self.constraint_list.count() == 0:
            self.constraint_list.addItem("No constraints")
    
    def setup_plots(self):
        self.figure.clear()
        
        self.fitness_ax = self.figure.add_subplot(121)
        self.fitness_ax.set_facecolor('#1e1e1e')
        self.fitness_ax.set_title('Fitness (Lower is Better)', color='white')
        self.fitness_ax.set_xlabel('Generation', color='white')
        self.fitness_ax.set_ylabel('Conflicts', color='white')
        self.fitness_ax.tick_params(colors='white')
        self.fitness_line, = self.fitness_ax.plot([], [], 'b-', linewidth=2)
        self.fitness_ax.grid(True, alpha=0.3)
        
        self.diversity_ax = self.figure.add_subplot(122)
        self.diversity_ax.set_facecolor('#1e1e1e')
        self.diversity_ax.set_title('Population Diversity', color='white')
        self.diversity_ax.set_xlabel('Generation', color='white')
        self.diversity_ax.set_ylabel('Diversity', color='white')
        self.diversity_ax.tick_params(colors='white')
        self.diversity_line, = self.diversity_ax.plot([], [], 'r-', linewidth=2)
        self.diversity_ax.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.canvas.draw()
    
    def update_plots(self):
        if self.solver and self.solver.fitness_history:
            gens = list(range(len(self.solver.fitness_history)))
            self.fitness_line.set_data(gens, self.solver.fitness_history)
            self.fitness_ax.relim()
            self.fitness_ax.autoscale_view()
            
            if self.solver.diversity_history:
                self.diversity_line.set_data(gens, self.solver.diversity_history)
                self.diversity_ax.relim()
                self.diversity_ax.autoscale_view()
            
            self.canvas.draw_idle()
    
    def update_n(self, value):
        self.current_n = value
        self.row_spin.setMaximum(value - 1)
        self.col_spin.setMaximum(value - 1)
        
        # Adjust cell size based on board size
        if value <= 8:
            cell_size = 60
        elif value <= 12:
            cell_size = 50
        else:
            cell_size = 40
        
        self.scene.cell_size = cell_size
        self.view.setFixedSize(value * cell_size + 20, value * cell_size + 20)
        self.scene.set_board(value, [-1] * value, self.constraints)
    
    def add_constraint(self):
        row = self.row_spin.value()
        col = self.col_spin.value()
        constraint_type = self.constraint_combo.currentText()
        
        if row >= self.current_n or col >= self.current_n:
            QMessageBox.warning(self, "Error", f"Row/Col must be < {self.current_n}")
            return
        
        if constraint_type == "Forbidden Cell":
            self.constraints.forbid(row, col)
        elif constraint_type == "Pinned Row":
            self.constraints.pin_row(row, col)
        elif constraint_type == "Pinned Column":
            self.constraints.pin_col(col, row)
        
        self.update_constraint_list()
        self.scene.set_board(self.current_n, self.scene.queens, self.constraints)
    
    def remove_constraint(self):
        current_row = self.constraint_list.currentRow()
        if current_row >= 0:
            self.constraint_list.takeItem(current_row)
            self.rebuild_constraints()
    
    def rebuild_constraints(self):
        self.constraints = Constraints()
        for i in range(self.constraint_list.count()):
            text = self.constraint_list.item(i).text()
            if "Forbidden" in text:
                parts = text.split("(")[1].split(")")[0]
                r, c = map(int, parts.split(","))
                self.constraints.forbid(r, c)
            elif "Pinned Row" in text:
                parts = text.split()
                r = int(parts[3])
                c = int(parts[5])
                self.constraints.pin_row(r, c)
            elif "Pinned Col" in text:
                parts = text.split()
                c = int(parts[3])
                r = int(parts[5])
                self.constraints.pin_col(c, r)
        
        self.scene.set_board(self.current_n, self.scene.queens, self.constraints)
    
    def clear_constraints(self):
        self.constraints = Constraints()
        self.update_constraint_list()
        self.scene.set_board(self.current_n, self.scene.queens, self.constraints)
    
    def start_solver(self):
        errors = self.constraints.validate(self.current_n)
        if errors:
            QMessageBox.warning(self, "Constraint Error", "\n".join(errors))
            return
        
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.n_spin.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.remove_btn.setEnabled(False)
        
        self.solutions_list.clear()
        self.solutions = []
        self.solutions_label.setText("Solutions Found: 0")
        
        self.solver = GASolver(
            n=self.current_n,
            constraints=self.constraints,
            pop_size=self.pop_size_spin.value(),
            mutation_rate=self.mutation_spin.value(),
            max_generations=self.gen_spin.value(),
            max_solutions=self.solutions_spin.value()
        )
        
        self.solver.progress_updated.connect(self.update_progress)
        self.solver.solution_found.connect(self.add_solution)
        self.solver.status_updated.connect(self.update_status)
        self.solver.generation_updated.connect(self.update_generation)
        
        self.solver.start()
        self.update_status(SolutionStatus.RUNNING, "Running...")
    
    def stop_solver(self):
        if self.solver and self.solver.isRunning():
            self.solver.stop()
            self.solver.wait()
        
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.n_spin.setEnabled(True)
        self.add_btn.setEnabled(True)
        self.remove_btn.setEnabled(True)
    
    def update_progress(self, gen, fitness, target, elapsed):
        self.generation_label.setText(f"Generation: {gen:,}")
        self.fitness_label.setText(f"Conflicts: {fitness}")
        self.time_label.setText(f"Time: {elapsed:.2f}s")
    
    def update_generation(self, gen, population, fitness):
        if population:
            self.scene.set_board(self.current_n, population[0], self.constraints)
    
    def add_solution(self, solution, generation, elapsed):
        if solution not in self.solutions:
            self.solutions.append(solution)
            self.solutions_list.addItem(f"Solution {len(self.solutions)}: {solution}")
            self.solutions_label.setText(f"Solutions Found: {len(self.solutions)}")
            
            if len(self.solutions) == 1:
                self.scene.set_board(self.current_n, solution, self.constraints)
    
    def display_solution(self, item):
        idx = self.solutions_list.row(item)
        if idx < len(self.solutions):
            self.scene.set_board(self.current_n, self.solutions[idx], self.constraints)
    
    def update_status(self, status, message):
        color_map = {
            SolutionStatus.SOLVED: "#4caf50",
            SolutionStatus.RUNNING: "#ff9800",
            SolutionStatus.NO_SOLUTION: "#f44336",
            SolutionStatus.STOPPED: "#9e9e9e"
        }
        
        self.status_label.setText(f"Status: {status.value}")
        self.status_label.setStyleSheet(f"font-weight: bold; color: {color_map.get(status, '#ffffff')};")
        
        if status in [SolutionStatus.SOLVED, SolutionStatus.NO_SOLUTION, SolutionStatus.STOPPED]:
            self.start_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.n_spin.setEnabled(True)
            self.add_btn.setEnabled(True)
            self.remove_btn.setEnabled(True)
    
    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
        elif event.key() == Qt.Key.Key_Escape and self.is_fullscreen:
            self.reset_view()
        else:
            super().keyPressEvent(event)
    
    def closeEvent(self, event):
        if self.solver and self.solver.isRunning():
            self.solver.stop()
            self.solver.wait()
        event.accept()

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()