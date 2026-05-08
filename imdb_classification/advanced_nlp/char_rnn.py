import torch
import torch.nn as nn
import numpy as np
import random
import urllib.request

class CharRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers=1):
        super(CharRNN, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Embedding: maps character index to vector
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        # RNN layer
        self.rnn = nn.RNN(hidden_size, hidden_size, num_layers, batch_first=True)
        # Fully connected layer to map RNN output to vocabulary
        self.fc = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, x, hidden):
        # x is of shape (batch, seq_len)
        out = self.embedding(x)
        out, hidden = self.rnn(out, hidden)
        
        # Reshape out to (batch * seq_len, hidden_size) to pass to dense layer
        out = out.reshape(-1, self.hidden_size)
        out = self.fc(out)
        
        return out, hidden
    
    def init_hidden(self, batch_size):
        # Initialize hidden state with zeros
        return torch.zeros(self.num_layers, batch_size, self.hidden_size)

def get_shakespeare_data():
    """Downloads a tiny snippet of Shakespeare text for training."""
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    try:
        response = urllib.request.urlopen(url)
        text = response.read().decode('utf-8')
        # We'll take an even smaller snippet (first 10000 chars) for quick local training
        return text[:10000]
    except:
        return "To be, or not to be, that is the question: Whether 'tis nobler in the mind to suffer."

def train_and_generate():
    print("=" * 60)
    print("Character-based RNN Text Generation")
    print("=" * 60)

    # 1. Load Data and create mappings
    text = get_shakespeare_data()
    chars = tuple(set(text))
    vocab_size = len(chars)
    
    char2int = {ch: i for i, ch in enumerate(chars)}
    int2char = {i: ch for i, ch in enumerate(chars)}
    
    encoded_text = np.array([char2int[ch] for ch in text])
    print(f"Data loaded: {len(text)} characters. Vocabulary size: {vocab_size}")

    # 2. Hyperparameters
    seq_length = 50
    hidden_size = 128
    num_layers = 1
    epochs = 100
    learning_rate = 0.01

    # 3. Initialize Model, Loss, Optimizer
    model = CharRNN(vocab_size, hidden_size, num_layers)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    print("\nTraining...")
    # Very simplified training loop grabbing random chunks
    model.train()
    for epoch in range(1, epochs + 1):
        # Pick a random starting index
        start_idx = random.randint(0, len(encoded_text) - seq_length - 1)
        
        # Input sequence
        x_seq = encoded_text[start_idx : start_idx + seq_length]
        # Target character (shifted by 1)
        y_seq = encoded_text[start_idx + 1 : start_idx + seq_length + 1]
        
        # Convert to torch tensors
        x_tensor = torch.tensor([x_seq], dtype=torch.long)
        y_tensor = torch.tensor(y_seq, dtype=torch.long)
        
        # Initialize hidden state
        hidden = model.init_hidden(batch_size=1)
        
        # Forward pass
        optimizer.zero_grad()
        output, hidden = model(x_tensor, hidden)
        
        # Calculate loss
        loss = criterion(output, y_tensor)
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        if epoch % 20 == 0:
            print(f"Epoch: {epoch}/{epochs} - Loss: {loss.item():.4f}")

    # 4. Generate Text Configuration
    print("\nGenerating Text...")
    model.eval()
    
    start_string = "Shakespear"
    gen_length = 100
    
    # Initialize hidden state
    hidden = model.init_hidden(batch_size=1)
    generated_text = start_string
    
    # Put start string into the model to build up the hidden state
    # (Without calculating loss/gradients)
    with torch.no_grad():
        for ch in start_string[:-1]:
            x_tensor = torch.tensor([[char2int[ch]]], dtype=torch.long)
            _, hidden = model(x_tensor, hidden)
    
        input_char = start_string[-1]
        
        # Generate characters one by one
        for _ in range(gen_length):
            x_tensor = torch.tensor([[char2int[input_char]]], dtype=torch.long)
            out, hidden = model(x_tensor, hidden)
            
            # Get the predicted probabilities for the next character
            prob = nn.functional.softmax(out[-1], dim=0).data.numpy()
            
            # Pick a character according to the predicted probability distribution
            char_idx = np.random.choice(vocab_size, p=prob)
            predicted_char = int2char[char_idx]
            
            generated_text += predicted_char
            input_char = predicted_char
            
    print("\n" + "=" * 60)
    print("OUTPUT:")
    print("=" * 60)
    print(generated_text)

if __name__ == "__main__":
    train_and_generate()