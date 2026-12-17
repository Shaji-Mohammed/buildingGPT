# Notes

- GPT (Generatively Pretrained Transformer), Transformer is the neural net that does the heavy lifting under the hood.
- It comes from the paper 'Attention is all you need'
- We'll be building/training a transformer based language model, a character-level language model.

### Data, Tokenization, Split

- We're using the shakespeare dataset provided by Karpathy
- Google uses SentencePiece for its tokanization whereas OpenAI uses TikToken is a BPE tokeniser
- we're using char tokeniser to keep things simple, with simple encode and decode functions.

- 90/10 split for train/validation set

### Loading data

- We never feed the entire text into the transformer at once as it would be computationally very expensive and prohibitive.
- We only train with chunks of the dataset, we basically sample random little chunks out of the training set and train on chunks at a time. these chunks have a max length and also called block size/context length etc.

```
block_size = 8
train_data[:block_size+1]
=> ([18, 47, 56, 57, 1, 15, 47, 58])
```

- When you sample a chunks of data as above, it has multiple examples packed into it and thats bcz all these chars follow each other. WHen we plug this into a transformer, we're simultanously going to train it to make predictions at every one of these positions.

- We train on all the 8 examples here, w/ context b/w 1 and block_size, it's done to make the transformer network be used to seeing context all the way from 1 to block_size. That will be useful during inference bcz while we can start sampling generation w/ as little as 1 char of context.

- We're going to have batches of mutiple chunks of text stacked up in a single tensor, for efficiancy, to keep GPUs busy, bcz they're very good at parrallel processing.

### Baseline

- We're starting off w/ building the simplest baseline model, which is the bigram Language Model

- we're passing in the inputs and targets to the BLM, then in the forward pass, we're passing the index to the 'token_embedding_table'

- token_embedding_table is vocab_size x vocab_size and we're using the nn.Embedding, which is a very thin wrapper around the tensor of shape vocabSize x vocab_size. When we pass the index, every element in our input is going to refer to this table and is going to pluck out a row of the table corresponding to its index.

- Ex: 24 in the input will go into the table and pluck out the 24th row etc.

- Then Pytorch will arrange this into a BTC tensor (Batch, Time , Channel) and then we're interpretting them as logits (scores for next char in the sequence)

- Currently the tokens only see themselves, they are not talking to each other.

- Now, to calc the loss function, we will use negative log likelihood loss, also called cross_entropy in PyTorch.

- We reshapre our logits as Pytorch expects either BxC or BxCxT. So we convert to BxC. we do the same to targets.

```
B, T, C = logits.shape
logits = logits.view(B * T, C)
targets = target.view(B * T)
```

- Since our vocab is 65 char, we can guess what our loss should be: `-ln(1/65) == 4.17`, we're getting 4.8

- `generate(self, idx, man_new_tokens)` - idx is (B, T) array, the job of generate is to take this B,T and extend it to be (B, T+1), (B, T+2) etc, and it will do that for max_new_tokens.
  - Whatever is predicted (at the buttom) is concatinated on top of the previous idx along the first dimension. (B, T+1) becomes the new idx.
  - Once we get the logits, we pluck out the last element in the time dimension (B, C), then we convert the logits to probabilities via `softmax`
  - Then use torch.multinomial() to sample from those probabilities and we ask pytorch to give us one sample (B, 1)
  - This fn is written to be general, but it's kind of rediculous bcz we're building a lot of context and concatinating it all and feeding into the model, since this is just a BLM, so to make a prediction we only need the previous char but we fed the entire sequence into the model.
  - Right now, the history isnt used but eventually the history will be used and thats why we want to do it this way.
