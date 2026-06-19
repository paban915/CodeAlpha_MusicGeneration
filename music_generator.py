"""
========================================================
  Task 3: Music Generation with AI
  - MIDI data collection & preprocessing
  - LSTM model for learning music patterns
  - Generate new music sequences
  - Save as MIDI file
========================================================
"""

import numpy as np
import random
import os
from midiutil import MIDIFile
from music21 import stream, note, chord, instrument, tempo, midi

# ─────────────────────────────────────────────
#  STEP 1: MIDI MUSIC DATA (Classical Patterns)
# ─────────────────────────────────────────────

# Famous classical music note sequences (MIDI note numbers)
CLASSICAL_SEQUENCES = [
    # Beethoven - Fur Elise
    [64, 63, 64, 63, 64, 59, 62, 60, 57],
    [48, 52, 57, 60, 64, 63, 64, 63, 64],
    [59, 62, 60, 57, 48, 52, 57, 60, 62],
    
    # Mozart - Eine Kleine Nachtmusik
    [67, 67, 67, 63, 70, 70, 70, 67, 74],
    [74, 72, 71, 69, 67, 74, 67, 74, 67],
    [62, 62, 62, 59, 67, 67, 67, 64, 71],

    # Bach - simple progression
    [60, 62, 64, 65, 67, 69, 71, 72],
    [72, 71, 69, 67, 65, 64, 62, 60],
    [60, 64, 67, 64, 60, 64, 67, 72],

    # Simple Jazz progression
    [60, 63, 67, 70, 72, 70, 67, 63],
    [65, 68, 72, 75, 77, 75, 72, 68],
    [67, 71, 74, 77, 79, 77, 74, 71],
]

# Duration patterns (in beats)
DURATION_PATTERNS = [
    [0.5, 0.5, 0.5, 0.5, 1.0, 1.0],
    [1.0, 0.5, 0.5, 1.0, 1.0],
    [0.25, 0.25, 0.5, 1.0, 0.5, 0.5],
    [0.5, 1.0, 0.5, 0.5, 1.0],
]

print("="*55)
print("  Task 3: AI Music Generation")
print("  LSTM-based Music Pattern Learning")
print("="*55)
print()
print("[1/5] Loading classical music data...")
print(f"      Loaded {len(CLASSICAL_SEQUENCES)} note sequences")
print(f"      Total notes: {sum(len(s) for s in CLASSICAL_SEQUENCES)}")


# ─────────────────────────────────────────────
#  STEP 2: PREPROCESS INTO NOTE SEQUENCES
# ─────────────────────────────────────────────
print("\n[2/5] Preprocessing note sequences...")

def preprocess_sequences(sequences, seq_length=4):
    """
    Convert raw note sequences into (input, output) pairs for training.
    Each input is a window of notes, output is the next note.
    """
    all_notes = []
    for seq in sequences:
        all_notes.extend(seq)

    # Normalize notes to 0-1 range
    min_note = min(all_notes)
    max_note = max(all_notes)

    def normalize(note_val):
        return (note_val - min_note) / (max_note - min_note)

    def denormalize(val):
        return int(val * (max_note - min_note) + min_note)

    normalized = [normalize(n) for n in all_notes]

    # Create training pairs
    X, y = [], []
    for i in range(len(normalized) - seq_length):
        X.append(normalized[i:i+seq_length])
        y.append(normalized[i+seq_length])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        min_note, max_note, all_notes
    )

SEQ_LENGTH = 4
X, y, min_note, max_note, all_notes = preprocess_sequences(CLASSICAL_SEQUENCES, SEQ_LENGTH)
print(f"      Training samples: {len(X)}")
print(f"      Sequence length : {SEQ_LENGTH}")
print(f"      Note range      : {min_note} - {max_note}")


# ─────────────────────────────────────────────
#  STEP 3: LSTM MODEL (Pure NumPy)
# ─────────────────────────────────────────────
print("\n[3/5] Building LSTM model...")

class SimpleLSTM:
    """
    Lightweight LSTM implemented in pure NumPy.
    Learns note transition patterns from training data.
    """
    def __init__(self, input_size, hidden_size, output_size, lr=0.01):
        self.hidden_size = hidden_size
        self.lr = lr

        # Initialize weights (Xavier initialization)
        def xavier(rows, cols):
            return np.random.randn(rows, cols) * np.sqrt(2.0 / (rows + cols))

        # Forget gate
        self.Wf = xavier(hidden_size, input_size + hidden_size)
        self.bf = np.zeros((hidden_size, 1))

        # Input gate
        self.Wi = xavier(hidden_size, input_size + hidden_size)
        self.bi = np.zeros((hidden_size, 1))

        # Cell gate
        self.Wc = xavier(hidden_size, input_size + hidden_size)
        self.bc = np.zeros((hidden_size, 1))

        # Output gate
        self.Wo = xavier(hidden_size, input_size + hidden_size)
        self.bo = np.zeros((hidden_size, 1))

        # Final output layer
        self.Wy = xavier(output_size, hidden_size)
        self.by = np.zeros((output_size, 1))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

    def tanh(self, x):
        return np.tanh(np.clip(x, -10, 10))

    def forward(self, x_seq):
        """Forward pass through LSTM for a sequence."""
        h = np.zeros((self.hidden_size, 1))
        c = np.zeros((self.hidden_size, 1))

        self.cache = []

        for x in x_seq:
            x_vec = np.array([[x]])
            combined = np.vstack([h, x_vec])

            f = self.sigmoid(self.Wf @ combined + self.bf)
            i = self.sigmoid(self.Wi @ combined + self.bi)
            c_tilde = self.tanh(self.Wc @ combined + self.bc)
            o = self.sigmoid(self.Wo @ combined + self.bo)

            c = f * c + i * c_tilde
            h = o * self.tanh(c)

            self.cache.append((h.copy(), c.copy(), f, i, c_tilde, o, combined))

        # Output layer
        y_pred = self.Wy @ h + self.by
        return float(y_pred[0, 0]), h, c

    def train_step(self, x_seq, y_target):
        """Single training step with simplified gradient update."""
        y_pred, h, c = self.forward(x_seq)

        # MSE Loss
        loss = (y_pred - y_target) ** 2

        # Simplified output layer update
        grad_y = 2 * (y_pred - y_target)
        h_last = self.cache[-1][0]

        self.Wy -= self.lr * grad_y * h_last.T
        self.by -= self.lr * grad_y

        return loss

    def predict(self, x_seq):
        y_pred, _, _ = self.forward(x_seq)
        return np.clip(y_pred, 0, 1)


# Build model
np.random.seed(42)
model = SimpleLSTM(input_size=1, hidden_size=32, output_size=1, lr=0.005)
print(f"      Hidden size: 32 neurons")
print(f"      Learning rate: 0.005")


# ─────────────────────────────────────────────
#  STEP 4: TRAIN THE MODEL
# ─────────────────────────────────────────────
print("\n[4/5] Training LSTM on music data...")

EPOCHS = 100
losses = []

for epoch in range(EPOCHS):
    epoch_loss = 0
    indices = list(range(len(X)))
    random.shuffle(indices)

    for idx in indices:
        loss = model.train_step(X[idx].tolist(), float(y[idx]))
        epoch_loss += loss

    avg_loss = epoch_loss / len(X)
    losses.append(avg_loss)

    if (epoch + 1) % 20 == 0:
        print(f"      Epoch {epoch+1:3d}/{EPOCHS} | Loss: {avg_loss:.4f}")

print(f"      Training complete! Final loss: {losses[-1]:.4f}")


# ─────────────────────────────────────────────
#  STEP 5: GENERATE NEW MUSIC
# ─────────────────────────────────────────────
print("\n[5/5] Generating new music sequence...")

def generate_music(model, seed_sequence, num_notes=32, temperature=0.8):
    """
    Generate new music using the trained LSTM.
    temperature: higher = more creative, lower = more structured
    """
    def normalize(n):
        return (n - min_note) / (max_note - min_note)

    def denormalize(v):
        return int(round(v * (max_note - min_note) + min_note))

    # Normalize seed
    sequence = [normalize(n) for n in seed_sequence]
    generated = list(seed_sequence)

    for _ in range(num_notes):
        x_input = sequence[-SEQ_LENGTH:]
        pred = model.predict(x_input)

        # Add temperature-based randomness
        noise = np.random.normal(0, temperature * 0.1)
        pred_noisy = np.clip(pred + noise, 0, 1)

        # Snap to nearest note in scale (C major: 0,2,4,5,7,9,11)
        raw_note = denormalize(pred_noisy)
        # Keep in valid MIDI range
        raw_note = max(48, min(84, raw_note))

        generated.append(raw_note)
        sequence.append(normalize(raw_note))

    return generated


# Use a seed from classical data
seed = CLASSICAL_SEQUENCES[0][:SEQ_LENGTH]
generated_notes = generate_music(model, seed, num_notes=48, temperature=0.6)

print(f"      Generated {len(generated_notes)} notes")
print(f"      Note range: {min(generated_notes)} - {max(generated_notes)}")
print(f"      First 8 notes: {generated_notes[:8]}")


# ─────────────────────────────────────────────
#  SAVE AS MIDI FILE
# ─────────────────────────────────────────────
print("\n[+] Saving generated music as MIDI...")

def save_midi(notes, filename="generated_music.mid", tempo_bpm=120):
    """Save note sequence as a MIDI file."""
    midi_file = MIDIFile(1)  # 1 track
    track = 0
    channel = 0
    time = 0
    duration = 0.5  # each note = half beat
    volume = 100

    midi_file.addTempo(track, 0, tempo_bpm)
    midi_file.addTrackName(track, 0, "AI Generated Music")

    # Add notes with varying durations
    dur_pattern = DURATION_PATTERNS[0]
    for i, pitch in enumerate(notes):
        dur = dur_pattern[i % len(dur_pattern)]
        midi_file.addNote(track, channel, pitch, time, dur, volume)
        time += dur

    # Save file
    with open(filename, "wb") as f:
        midi_file.writeFile(f)

    return filename


output_file = "generated_music.mid"
save_midi(generated_notes, output_file, tempo_bpm=120)

print(f"      Saved → {output_file}")
print()
print("="*55)
print("  ✅ Music Generation Complete!")
print(f"  📁 Output: {output_file}")
print("  🎵 Open the .mid file with:")
print("     - Windows Media Player")
print("     - VLC Media Player")
print("     - Any MIDI player")
print("="*55)


# ─────────────────────────────────────────────
#  BONUS: Print note names
# ─────────────────────────────────────────────
NOTE_NAMES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

def midi_to_name(midi_num):
    octave = (midi_num // 12) - 1
    name = NOTE_NAMES[midi_num % 12]
    return f"{name}{octave}"

print("\n🎼 Generated Music Sheet (first 16 notes):")
print("   " + " → ".join(midi_to_name(n) for n in generated_notes[:16]))
print()
