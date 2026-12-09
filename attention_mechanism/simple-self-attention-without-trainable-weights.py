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
# computing w(omega) this is attention score - basically a dot product(this gives a measure of similarity)
query = inputs[1]
attn_scores_2 = torch.empty(inputs.shape[0])
for i, x_i in enumerate(inputs):
    attn_scores_2[i] = torch.dot(x_i,query)
print(attn_scores_2)

#now we normalize the score so the sum is equal to 1 - this keeps stability during training in llm
attn_weights_2_tmp = attn_scores_2/attn_scores_2.sum()
print("Attention weights:",attn_weights_2_tmp) #attention weights(alpha)
print("Sum:",attn_weights_2_tmp.sum())

#softmax function for normalizing(recommended to use)(always return positive values[which help us to interpret the wights a probabilities]) this can give error with long text therefore advised to use PyTorch softmax
def softmax_naive(x):
    return torch.exp(x)/torch.exp(x).sum(dim=0)

attn_weights_2_naive = softmax_naive(attn_scores_2)
print("Attention weights:",attn_weights_2_naive) #attention weights(alpha)[weights represnt the relationship btw the elements of the sentence with each other including itself] higher weight means high importance of the relation
print("Sum:",attn_weights_2_naive.sum())

#PyTorch softmax
attn_weights_2 = torch.softmax(attn_scores_2,dim=0)
print("Attention weights:",attn_weights_2) #attention weights(alpha)
print("Sum:",attn_weights_2.sum())

#context verctor(z)
query = inputs[1]
context_vec_2 = torch.zeros(query.shape)
for i,x_i in enumerate(inputs):
    context_vec_2+=attn_weights_2[i]*x_i
print(context_vec_2)

#for all the input rows - calculating attention score
attn_scores = torch.empty(6,6)
for i,x_i in enumerate(inputs):
    for j,x_j in enumerate(inputs):
        attn_scores[i,j] = torch.dot(x_i,x_j)
print(attn_scores)

#for loops are slow and we will obtain the attention score using matrix multiplication
attn_scores = inputs @ inputs.T
print(attn_scores)

#now we calculate attention weights
attn_weights = torch.softmax(attn_scores,dim=-1)
print(attn_weights)

#multiplying the weights to the input to get context vector and summing them which is matrix multiplication
all_context_vecs = attn_weights @ inputs
print(all_context_vecs)