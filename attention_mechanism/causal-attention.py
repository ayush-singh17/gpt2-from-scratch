import torch
import torch.nn as nn
inputs = torch.tensor(
    [[0.43,0.15,0.89], #Your    (x^1)
     [0.55,0.87,0.66], #journey (x^2)
     [0.57,0.85,0.64], #starts  (x^3)
     [0.22,0.58,0.33], #with    (x^4)
     [0.77,0.25,0.10], #one     (x^5)
     [0.05,0.80,0.55]] #step    (x^6)
)
class SelfAttention_v2(nn.Module):
    def __init__(self,d_in,d_out,qkv_bias=False):
        super().__init__()
        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)

    def forward(self,x):
            keys = self.W_key(x)
            queries = self.W_query(x)
            values = self.W_value(x)
            attn_scores = queries @ keys.T #omega
            attn_weights = torch.softmax(
                attn_scores/keys.shape[-1]**0.5,dim=-1
            )
            context_vec = attn_weights @ values
            return context_vec


d_in = inputs.shape[1] #input embedding size
d_out = 2 #output embedding size
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in,d_out)

#created the normalized attention weights
queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(
     attn_scores/keys.shape[-1]**0.5,dim=-1
)
print(attn_weights)

#now we will create a mask
context_length = attn_scores.shape[0]
mask_simple = torch.tril(torch.ones(context_length,context_length))
print(mask_simple)

#now we will multiply this mask - to apply the mask on the attention weights matrix
masked_simple = attn_weights*mask_simple
print(masked_simple)

#now we will renormalize the attention weights matrix
row_sums = masked_simple.sum(dim=-1,keepdim=True)
masked_simple_norm = masked_simple/row_sums
print(masked_simple_norm)

#now we will normalize using softmax(what we are doing id rather than filling 0 in the upper triangle we will fill 1 and then replace the 1s with -inf(infinity))
mask = torch.triu(torch.ones(context_length,context_length),diagonal=1)
masked = attn_scores.masked_fill(mask.bool(),-torch.inf) # mask.bool() turns 1 into True and 0 into False. Then masked_fill reads each position: True means replace the score with -inf, and False means keep the score.
print(masked)

attn_weights = torch.softmax(masked/keys.shape[-1]**0.5,dim=-1)
print(attn_weights)

#now we will apply dropout technique so that our model does not overfit
torch.manual_seed(123)
dropout = torch.nn.Dropout(0.5) # we are droping 50% of attention weights(Each element independently has a 50% chance of becoming 0)
example = torch.ones(6,6) #here we create a matrix on 1s
print(dropout(example))

#now we will apply this in attention weights
torch.manual_seed(123)
print(dropout(attn_weights))

#now we will create a causal attention class with masking and dropout
batch = torch.stack((inputs,inputs),dim=0)
print(batch.shape) #2 inputs with 6 tokens each; each token has embedding dimension 3

class CausalAttention(nn.Module):
    def __init__(self,d_in,d_out,context_length,dropout,qkv_bias=False):
        super().__init__()
        self.d_out = d_out
        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
             'mask',
             torch.triu(torch.ones(context_length,context_length),diagonal=1)
        )

    def forward(self,x):
            b, num_tokens, d_in = x.shape #the shape of the batch is [2,6,3](2 inputs with 6 tokens each; each token has embedding dimension 3)
            keys = self.W_key(x)
            queries = self.W_query(x)
            values = self.W_value(x)
            attn_scores = queries @ keys.transpose(1,2) # this only transposes the 1st and the 2nd dimensions aka only 6,3 in [2,6,3]
            attn_scores.masked_fill_(
                 self.mask.bool()[:num_tokens, :num_tokens],-torch.inf
            )
            attn_weights = torch.softmax(
                attn_scores/keys.shape[-1]**0.5,dim=-1
            )
            context_vec = attn_weights @ values
            return context_vec


#now applying th class
torch.manual_seed(123)
context_length = batch.shape[1]
ca = CausalAttention(d_in,d_out,context_length,0.0)
context_vecs = ca(batch)
print("context_vecs.shape: ",context_vecs.shape)