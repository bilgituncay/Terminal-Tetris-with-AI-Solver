#!/usr/bin/env python3
"""
tetris_ga.py

Terminal Tetris with a Genetic Algorithm AI trainer.

Usage examples:
    python tetris_ga.py --mode human
    python tetris_ga.py --mode ai-watch --load best_genome.pkl
    python tetris_ga.py --mode train --generations 50 --pop-size 40

"""

import sys
import time
import random
import math
import argparse
import pickle
import curses
from copy import deepcopy
from collections import deque

# -----------------------------
# TETROMINOES and utilities
# -----------------------------
# Represent shapes as lists of rotation matrices of 4x4 or minimal bounding boxes

TETROMINOES = {
    'I': [
        [[0,0,0,0],
         [1,1,1,1],
         [0,0,0,0],
         [0,0,0,0]],
        [[0,0,1,0],
         [0,0,1,0],
         [0,0,1,0],
         [0,0,1,0]]
    ],
    'O': [
        [[0,0,0,0],
         [0,1,1,0],
         [0,1,1,0],
         [0,0,0,0]]
    ],
    'T': [
        [[0,0,0],
         [1,1,1],
         [0,1,0]],
        [[0,1,0],
         [1,1,0],
         [0,1,0]],
        [[0,1,0],
         [1,1,1],
         [0,0,0]],
        [[0,1,0],
         [0,1,1],
         [0,1,0]]
    ],
    'S': [
        [[0,0,0],
         [0,1,1],
         [1,1,0]],
        [[1,0,0],
         [1,1,0],
         [0,1,0]]
    ],
    'Z': [
        [[0,0,0],
         [1,1,0],
         [0,1,1]],
        [[0,1,0],
         [1,1,0],
         [1,0,0]]
    ],
    'J': [
        [[0,0,0],
         [1,1,1],
         [0,0,1]],
        [[0,1,0],
         [0,1,0],
         [1,1,0]],
        [[1,0,0],
         [1,1,1],
         [0,0,0]],
        [[0,1,1],
         [0,1,0],
         [0,1,0]]
    ],
    'L': [
        [[0,0,0],
         [1,1,1],
         [1,0,0]],
        [[1,1,0],
         [0,1,0],
         [0,1,0]],
        [[0,0,1],
         [1,1,1],
         [0,0,0]],
        [[0,1,0],
         [0,1,0],
         [0,1,1]]
    ]
}

PIECE_NAMES = list(TETROMINOES.keys())

def rotate_shape(shape):
    # Rotate 2D matrix clockwise.
    return [list(reversed(col)) for col in zip(*shape)]

# -----------------------------
# GAME: Board, piece handling
# -----------------------------
class Piece:
    def __init__(self, name):
        self.name = name
        self.rotations = deepcopy(TETROMINOES[name])
        # Ensure all rotations are normalized rectangular lists.
        self.rotation_index = 0
    
    @property
    def shape(self):
        return self.rotations[self.rotation_index]
    
    def rotate(self):
        self.rotation_index = (self.rotation_index + 1) % len(self.rotations)

    def width(self):
        return len(self.shape[0])
    
    def height(self):
        return len(self.shape)
    
    def get_cells(self):
        cells = []
        shape = self.shape
        for r, row in enumerate(shape):
            for c, v in enumerate(row):
                if v:
                    cells.append((r, c))
        return cells
    
    def copy(self):
        p = Piece(self.name)
        p.rotations = deepcopy(self.rotations)
        p.rotation_index = self.rotation_index
        return p
    
class Board:
    def __init__(self, rows = 20, cols = 10):
        self.rows = rows
        self.cols = cols
        self.grid = [[0] * cols for _ in range(rows)]

    def clone(self):
        b = Board(self.rows, self.cols)
        b.grid = [row[:] for row in self.grid]
        return b
    
    def inside(self, r, c):
        return 0 <= r < self.rows and 0 <= c < self.cols
    
    def cell (self, r, c):
        if not self.inside(r, c):
            return 1
        return self.grid[r][c]
    
    def place_piece(self, piece, top, left):
        for r, row in enumerate(piece.shape):
            for c, v in enumerate(row):
                if v:
                    br, bc = top + r, left + c
                    if not self.inside(br, bc):
                        return False
                    if self.grid[br][bc]:
                        return False
        for r, row in enumerate(piece.shape):
            for c, v in enumerate(row):
                if v:
                    br, bc = top + r, left + c
                    self.grid[br][bc] = 1
        return True
    
    def clear_lines(self):
        new_rows = [row for row in self.grid if not all(row)]
        lines_cleared = self.rows - len(new_rows)
        while len(new_rows) < self.rows:
            new_rows.insert(0, [0] * self.cols)
        self.grid = new_rows
        return lines_cleared
    
    def get_heights(self):
        heights = [0] * self.cols
        for c in range(self.cols):
            h = 0
            for r in range(self.rows):
                if self.grid[r][c]:
                    h = self.rows - r
                    break
            heights[c] = h
        return heights
    
    def aggregate_height(self):
        return sum(self.get_heights())
    
    def bumpiness(self):
        h = self.get_heights()
        return sum(abs(h[i] - h[i + 1]) for i in range(len(h) - 1))
    
    def holes(self):
        holes = 0
        for c in range(self.cols):
            block_found = False
            for r in range(self.rows):
                if self.grid[r][c]:
                    block_found = True
                elif block_found:
                    holes += 1
        return holes
    
    def completed_lines(self):
        return sum(1 for row in self.grid if all(row))
    
    def completed_lines(self):
        return sum(1 for row in self.grid if all(row))
    
    def max_height(self):
        h = self.get_heights()
        return max(h)
    
    def is_game_over(self):
        return any(self.grid[0])
    
# -----------------------------
# Tetris Game engine
# -----------------------------

class TetrisGame:
    def __init__(self, rows = 20, cols = 10, rng = None):
        self.board = Board(rows, cols)
        self.score = 0
        self.level = 1
        self.lines = 0
        self.rng = rng or random.Random()
        self.bag = []
        self.next_piece = self._draw_piece()
        self.current_piece = self._draw_piece()
        self.current_r = 0
        self.current_c = (cols - len(self.current_piece.shape[0])) // 2
        self.is_over = False

    def _draw_piece(self):
        if not self.bag:
            self.bag = PIECE_NAMES[:]
            self.rng.shuffle(self.bag)
        name = self.bag.pop()
        return Piece(name)
    
    def spawn(self):
        self.current_piece = self.next_piece
        self.next_piece = self._draw_piece()
        self.current_r = 0
        self.current_c = (self.board.cols - len(self.current_piece.shape[0])) // 2
        if not self._valid_position(self.current_piece, self.current_r, self.current_c):
            self.is_over = True
    
    def _valid_position(self, piece, r, c):
        for pr, row in enumerate(piece.shape):
            for pc, v in enumerate(row):
                if v:
                    br, bc = r + pr, c + pc
                    if not self.board.inside(br, bc):
                        return False
                    if self.board.grid[br][bc]:
                        return False
        return True
    
    def hard_drop(self):
        r = self.current_r
        while self._valid_position(self.current_piece, r + 1, self.current_c):
            r += 1
        self.board.place_piece(self.current_piece, r, self.current_c)
        lines = self.board.clear_lines()
        self._on_piece_locked(lines)
        self.spawn()
        return lines
    
    def soft_drop(self):
        if self._valid_position(self.current_piece, self.current_r + 1, self.current_c):
            self.current_r += 1
            return True
        return False
    
    def move(self, dc):
        if self._valid_position(self.current_piece, self.current_r, self.current_c + dc):
            self.current_c += dc
            return True
        return False
    
    def rotate(self):
        old_index = self.current_piece.rotation_index
        self.current_piece.rotate()
        if not self._valid_position(self.current_piece, self.current_r, self.current_c):
            self.current_piece.rotation_index = old_index
            return False
        return True
    
    def step(self):
        if not self.soft_drop():
            lines = self.hard_drop()
            return lines
        return 0
    
    def _on_piece_locked(self, lines):
        self.lines += lines
        self.score += lines * 100

# -----------------------------
# AI evaluation and search
# -----------------------------

def evaluate_board(board: Board, weights):
    # Weights: Dictionary with keys for heuristics.

    agg = board.aggregate_height()
    holes = board.holes()
    bump = board.bumpiness()
    lines = board.completed_lines()
    maxh = board.max_height()
    # Linear evaluation. (higher is better)
    score = (weights['lines'] * lines +
             weights['agg_height'] * (-agg) +
             weights['holes'] * (-holes) +
             weights['bumpiness'] * (-bump) +
             weights['max_height'] * (-maxh))
    return score

class SimpleAI:
    """
    Chooses the best placement by enumerating all rotations and
    columns, scoring the resulting board with the given weight vector.
    """

    def __init__(self, weights, rng = None):
        self.weights = weights
        self.rng = rng or random.Random()

    def choose_action(self, game: TetrisGame):
        piece = game.current_piece
        best_score = -1e9
        best_action = None # (rotation_index, column, resulting row)
        # For each rotation.
        for rot_i in range(len(piece.rotations)):
            p = piece.copy()
            p.rotation_index = rot_i
            width = len(p.shape[0])
            for col in range(0, game.board.cols - width + 1):
                # Drop
                r = 0
                while game.board.inside(r + 1, col) and self._fits(p, game.board, r + 1, col):
                    r += 1
                # If cannot flip, skip.
                if not self._fits(p, game.board, r, col):
                    continue
                b2 = game.board.clone()
                b2.place_piece(p, r, col)
                lines_cleared = b2.clear_lines()
                # Evaluate after line clears.
                val = evaluate_board(b2, self.weights)
                # Incorporate immediate lines more strongly
                val += self.weights.get('immediate_lines_bonus', 0) * lines_cleared
                if val > best_score:
                    best_score = val
                    best_action = (rot_i, col, r)
        # Fallback: random legal move.
        if best_action is None:
            # Pick random legal rotation/column that fits.
            candidates = []
            for rot_i in range(len(piece.rotations)):
                p = piece.copy()
                p.rotation_index = rot_i
                width = len(p.shape[0])
                for col in range(0, game.board.cols - width + 1):
                    r = 0
                    while game.board.inside(r + 1, col) and self._fits(p, game.board, r + 1, col):
                        r += 1
                    if self._fits(p, game.board, r, col):
                        candidates.append((rot_i, col, r))
            if candidates:
                best_action = self.rng.choice(candidates)
            else:
                # No move: game over.
                return None
        return best_action
    
    def _fits(self, p, board, r, c):
        for pr, row in enumerate(p.shape):
            for pc, v in enumerate(row):
                if v:
                    br, bc = r + pr, c + pc
                    if not board.inside(br, bc):
                        return False
                    if board.grid[br][bc]:
                        return False
        return True

# -----------------------------
# Simple Genetic Algorithm
# -----------------------------
def random_weights(rng = None):
    rng = rng or random.Random()
    return {
        'lines': rng.uniform(0.5, 2.0),
        'agg_height': rng.uniform(-1.0, -0.1),
        'holes': rng.uniform(-2.0, -0.1),
        'bumpiness': rng.uniform(-1.5, -0.05),
        'max_height': rng.uniform(-1.0, -0.01),
        'immediate_lines_bonus': rng.uniform(0.0, 2.0)
    }

def mutate_weights(w, rng = None, mutation_rate = 0.1, mutation_scale = 0.3):
    rng = rng or random.Random()
    nw = w.copy()
    for i in nw:
        if rng.random() < mutation_rate:
            nw[i] += rng.uniform(-mutation_scale, mutation_scale) * abs(nw[i] if nw[i] != 0 else 1.0)
    return nw

def crossover_weights(a, b, rng = None):
    rng = rng or random.Random()
    child = {}
    for i in a:
        child[i] = a[i] if rng.random() < 0.5 else b[i]
    return child

def play_headless(weights, seed = None, max_steps = 1000, rows = 20, cols = 10, rng = None):
    rng = rng or random.Random(seed)
    g = TetrisGame(rows, cols, rng)
    # Ensure spawn is validated
    g.spawn()
    ai = SimpleAI(weights, rng)
    steps = 0
    while not g.is_over and steps < max_steps:
        act = ai.choose_action(g)
        if act is None:
            break
        rot_i, col, drop_r = act
        # Set piece rotation
        g.current_piece.rotation_index = rot_i
        # Hard place at column: find top row to place shape
        # Compute final row by dropping

        r = 0
        while g._valid_position(g.current_piece, r + 1, col):
            r += 1
        g.board.place_piece(g.current_piece, r, col)
        lines = g.board.clear_lines()
        g._on_piece_locked(lines)
        g.spawn()
        steps += 1
    fitness = g.lines * 10.0 + g.score / 100.0 - g.board.max_height()
    return fitness, g

class GeneticTrainer:
    def __init__(self, pop_size = 30, survivors = 8, mutation_rate = 0.15, rng = None):
        self.pop_size = pop_size
        self.survivors = survivors
        self.mutation_rate = mutation_rate
        self.rng = rng or random.Random()

    def initialize(self):
        self.population = [random_weights(self.rng) for _ in range(self.pop_size)]
    
    def evaluate_population(self, trials = 3, max_steps = 1000):
        # Return fitnesses list containing average fitness and genome.
        fitnesses = []
        for i, ind in enumerate(self.population):
            total = 0.0
            for t in range(trials):
                seed = self.rng.randint(0, 2 ** 31 - 1)
                fit, _ = play_headless(ind, seed = seed, max_steps = max_steps, rng = self.rng)
                total += fit
            avg = total / trials
            fitnesses.append((avg, ind))
        fitnesses.sort(key = lambda x: x[0], reverse = True)
        return fitnesses
    
    def epoch(self, trials = 3, max_steps = 1000):
        fitnesses = self.evaluate_population(trials, max_steps)
        survivors = [ind for _, ind in fitnesses[:self.survivors]]
        best_fitness, best_ind = fitnesses[0]
        new_pop = survivors[:]
        while len(new_pop) < self.pop_size:
            a = self.rng.choice(survivors)
            b = self.rng.choice(survivors)
            child = crossover_weights(a, b, self.rng)
            child = mutate_weights(child, self.rng, mutation_rate = self.mutation_rate)
            new_pop.append(child)
        self.population = new_pop
        return best_fitness, best_ind, fitnesses
    
# -----------------------------
# Terminal UI using curses
# -----------------------------

def draw_game(stdscr, game: TetrisGame, offset_y = 1, offset_x = 1):
    stdscr.erase()
    board = game.board
    # Draw borders
    for i in range(board.rows + 2):
        stdscr.addstr(offset_y + i, offset_x - i, "|")
        stdscr.addstr(offset_y + i, offset_x + board.cols * 2, "|")
    stdscr.addstr(offset_y + board.rows + 1, offset_x - 1, "+" + "-" * (board.cols * 2) + "+")
    # Grid
    for r in range(board.rows):
        for c in range(board.cols):
            ch = ' ' if board.grid[r][c] == 0 else '[]'
            stdscr.addstr(offset_y + r, offset_x + c * 2, ch)
    # Current piece
    p = game.current_piece
    for pr, row in enumerate(p.shape):
        for pc, v in enumerate(row):
            if v:
                rr = game.current_r + pr
                cc = game.current_c + pc
                if 0 <= rr < board.rows and 0 <= cc < board.cols:
                    stdscr.addstr(offset_y + rr, offset_x + cc * 2, '()')
    # Next piece
    stdscr.addstr(offset_y, offset_x + board.cols * 2 + 4, "Next:")
    for pr, row in enumerate(game.next_piece.shape):
        for pc, v in enumerate(row):
            ch = '[]' if v else ' '
            stdscr.addstr(offset_y + 1 + pr, offset_x + board.cols * 2 + 4 + pc * 2, ch)
    # Stats
    stdscr.addstr(offset_y + 8, offset_x + board.cols * 2 + 4, f"Score: {game.score}")
    stdscr.addstr(offset_y + 9, offset_x + board.cols * 2 + 4, f"Lines: {game.lines}")
    stdscr.addstr(offset_y + 10, offset_x + board.cols * 2 + 4, f"Level: {game.level}")
    stdscr.refresh()

def human_play(stdscr):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(100)
    game = TetrisGame()
    game.spawn()
    drop_interval = 0.7
    last_drop = time.time()
    paused = False

    while True:
        now = time.time()
        c = stdscr.getch()
        if c != -1:
            if c == curses.KEY_LEFT:
                game.move(-1)
            if c == curses.KEY_RIGHT:
                game.move(1)
            if c == curses.KEY_UP:
                game.rotate()
            if c == curses.KEY_DOWN:
                game.soft_drop()
            elif c == ord(' '):
                game.hard_drop()
            elif c == ord('p'):
                paused = not paused
            elif c == ord('q'):
                break
        if not paused and now - last_drop > drop_interval:
            game.step()
            last_drop = now
        draw_game(stdscr, game)
        if game.is_over:
            stdscr.addstr(1, 1 + game.board.cols * 2 + 4, " GAME OVER ")
            stdscr.getch()
            break

def ai_watch(stdscr, weights, speed = 0.05):
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.timeout(50)
    rng = random.Random()
    game = TetrisGame(rng = rng)
    game.spawn()
    paused = False
    ai = SimpleAI(weights, rng)
    while True:
        c = stdscr.getch()
        if c == ord('q'):
            break
        if c == ord('p'):
            paused = not paused
        if paused:
            time.sleep(0.05)
            continue
        act = ai.choose_action(game)
        if act is None:
            game.is_over = True
        else:
            rot_i, col, drop_r = act
            game.current_piece.rotation_index = rot_i
            r = 0
            while game._valid_position(game.current_piece, r, col):
                r += 1
            game.board.place_piece(game.current_piece, r, col)
            lines = game.board.clear_lines()
            game._on_piece_locked(lines)
            game.spawn()
        draw_game(stdscr, game)
        time.sleep(speed)
        if game.is_over:
            stdscr.addstr(1, 1 + game.board.cols * 2 + 4, " AI GAME OVER")
            stdscr.getch()
            break

# -----------------------------
# CLI and main() function
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description= "Terminal Tetris with GA AI")
    parser.add_argument('--mode', choices= ['human', 'ai-watch', 'train'], default= 'human',
                        help= 'Run mode: human (play), ai-watch (observe AI), train (evolve)')
    parser.add_argument('--generations', type= int, default= 30, help= 'Number of GA generations (train mode)')
    parser.add_argument('--pop-size', type= int, default= 30, help= 'Population size (train mode)')
    parser.add_argument('--survivors', type= int, default= 6, help= 'Top survivors to keep each generation')
    parser.add_argument('--trials', type= int, default= 3, help= 'Games per genome when evaluating fitness')
    parser.add_argument('--load', type= str, default= None, help= 'Load genome pickle (for ai-watch)')
    parser.add_argument('--save', type= str, default= 'best_genome.pkl', help= 'File to save best genome')
    parser.add_argument('--watch-speed', type= float, default= 0.08, help= 'AI watch speed (seconds)')
    args = parser.parse_args()

    if args.mode == 'human':
        curses.wrapper(human_play)
        return
    
    if args.mode == 'ai-watch':
        if args.load:
            try:
                with open(args.load, 'rb') as f:
                    weights = pickle.load(f)
            except Exception as e:
                print("Failed to load genome:", e)
                return
        else:
            weights = random_weights()
            print("No genome loaded; using random weights. Press any key to start/stop. Press q to quit.")
        time.sleep(0.5)
        curses.wrapper(lambda s: ai_watch(s, weights, speed = args.watch_speed))
        return
    
    if args.mode == 'train':
        trainer = GeneticTrainer(pop_size = args.pop_size, survivors = args.survivors)
        trainer.initialize()
        best_overall = None
        best_score_overall = -1e9
        for gen in range(1, args.generations + 1):
            best_fitness, best_ind, fitnesses = trainer.epoch(trials = args.trials)
            print(f"Generation {gen}: best fitness {best_fitness:.2f}")
            if best_fitness > best_score_overall:
                best_score_overall = best_fitness
                best_overall = best_ind
                try:
                    with open(args.save, 'wb') as f:
                        pickle.dump(best_overall, f)
                except Exception as e:
                    print("Warning: failed to save best genome: ", e)
            top5 = fitnesses[:5]
            print(" Top 5 fitness:", [round(f,2) for f,_ in top5])
        print("Training complete. Best fitness: ", best_score_overall)
        print("Best weights: ", best_overall)
        print("Saved to", args.save)
        return
    
if __name__ == "__main__":
    main()
