import torch
#a sample embedding vector
inputs = torch.tensor(
    [[0.43,0.15,0.89], #Your    (x^1)
     [0.55,0.87,0.66], #journey (x^2)
     [0.57,0.85,0.64], #starts  (x^3)
     [0.22,0.58,0.33], #with    (x^4)
     [0.77,0.25,0.10], #one     (x^5)
     [0.05,0.80,0.55]] #step    (x^6)
)
x_2 = inputs[1]
d_in = inputs.shape[1] #input embedding size
d_out = 2 #output embedding size

torch.manual_seed(123)
#now we create the three weight matrices(random weights)
W_query = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False) #requires_grad = False to reduce the clutter in the outputs but for model training we will use it as True to update these matrices for model training
W_key = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in,d_out),requires_grad=False)

#now we compute the query,key,value vetors
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value
print(query_2)

#to calculate one context vetor we need all the key and value weights for each input vector
keys = inputs @ W_key
values = inputs @ W_value
print(keys.shape)
print(values.shape)

#now we compute attention score for 2nd element wrt 2nd element
keys_2 = keys[1]
attn_scrore_22 = query_2.dot(keys_2)
print(attn_scrore_22)

#attention score for 2nd element wrt to everyother element and with itself also
attn_score_2 = query_2 @ keys.T
print(attn_score_2)

#now we go from attention score to attention weights
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_score_2/d_k**0.5,dim=-1)
print(attn_weights_2)

#now we compute the context vector
context_vec_2 = attn_weights_2 @ values
print(context_vec_2)

#self-attention class with nn.Parameter
import torch.nn as nn
class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Parameter(torch.rand(d_in,d_out))
        self.W_key = nn.Parameter(torch.rand(d_in,d_out))
        self.W_value = nn.Parameter(torch.rand(d_in,d_out))

    def forward(self,x):
        keys = x @ self.W_key
        queries = x @ self.W_query
        values = x @ self.W_value
        attn_scores = queries @ keys.T #omega
        attn_weights = torch.softmax(
            attn_scores/keys.shape[-1]**0.5,dim=-1
        )
        context_vec = attn_weights @ values
        return context_vec


#now we use the class
torch.manual_seed(123)
sa_v1 = SelfAttention_v1(d_in,d_out)
print(sa_v1(inputs))

#self attention class with nn.Linear this is effecient when bias are disabled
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

#now we will use the class
torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in,d_out)
print(sa_v2(inputs))

#exercise 3.1
print(sa_v2.W_query.weight.shape)
print(sa_v1.W_query.shape)
with torch.no_grad():
    sa_v1.W_query.copy_(sa_v2.W_query.weight.T)
    sa_v1.W_key.copy_(sa_v2.W_key.weight.T)
    sa_v1.W_value.copy_(sa_v2.W_value.weight.T)
print(sa_v1(inputs))