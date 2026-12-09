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
batch = torch.stack((inputs,inputs),dim=0)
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

#creating the multihead attention class
class MultiHeadAttentionWrapper(nn.Module):
    def __init__(self,d_in,d_out,context_length,dropout,num_heads,qkv_bais=False):
        super().__init__()
        self.heads = nn.ModuleList(
            [CausalAttention(
                d_in,d_out,context_length,dropout,qkv_bais
            )for _ in range(num_heads)]
        )

    def forward(self,x):
        return torch.cat([head(x) for head in self.heads],dim=-1)

#applying the class
torch.manual_seed(123)
context_length = batch.shape[1] #this is the number of tokens
d_in,d_out = 3,2 # make 2 to 1 and we solved the exercise3.2(why because context_dimention = d_out*num_heads)
mha = MultiHeadAttentionWrapper(
     d_in,d_out,context_length,0.0,num_heads=2
)
context_vecs = mha(batch)
print(context_vecs)
print("context vecs shape: ",context_vecs.shape)

#now we will combine the casual and multihead attention class and make it into one class
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out,context_length,dropout,num_heads,qkv_bias=False):
        super().__init__()
        assert(d_out % num_heads == 0), \
            "d_out must be divisible by num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads #Reduces the projection dim to match the desired output dim
        self.W_query = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_key = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.W_value = nn.Linear(d_in,d_out,bias=qkv_bias)
        self.out_proj = nn.Linear(d_out,d_out) #Uses a Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            'mask',
            torch.triu(torch.ones(context_length,context_length),diagonal=1)
        )

    def forward(self,x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        keys = keys.view(b,num_tokens,self.num_heads,self.head_dim)
        values = values.view(b,num_tokens,self.num_heads,self.head_dim)
        queries = queries.view(b,num_tokens,self.num_heads,self.head_dim)
        keys = keys.transpose(1,2)
        queries = queries.transpose(1,2)
        values=values.transpose(1,2)
        attn_scores = queries @ keys.transpose(2,3)
        attn_scores.masked_fill_(
                self.mask.bool()[:num_tokens, :num_tokens],-torch.inf
        )
        attn_weights = torch.softmax(
            attn_scores/keys.shape[-1]**0.5,dim=-1
        )
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1,2)
        context_vec = context_vec.contiguous().view(
            b,num_tokens,self.d_out
        )
        context_vec = self.out_proj(context_vec)
        return context_vec

#now we apply the class
torch.manual_seed(123)
batch_size, context_length, d_in = batch.shape
d_out = 2
mha = MultiHeadAttention(d_in,d_out,context_length,0.0,num_heads=2)
context_vecs = mha(batch)
print(context_vecs)
print(context_vecs.shape)

torch.manual_seed(123)
mha = MultiHeadAttention(768,768,1024,0.0,num_heads=12) #exercise 3.3
