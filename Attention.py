# with help of surrenduing word llm can identify themeinig of the sentence even the word has smaening if the word appiers for different sentence the menig can chnge like how our brine is understanding the diferrent of every sentence to  he mechnism help to understand that.

#step 1 
embedding = {
    "river": [0.0, 1.0],
    "money": [1.0, 0.0],
    "bank":  [0.6, 0.4],
}

sentence_a = ['river', 'bank']
sentence_b = ['money' , 'bank']

card_a=[]
for word in sentence_a:
    card_a.append(embedding[word]) # embedding loop the one card per word

card_b = []
for word in sentence_b:
    card_b .append(embedding[word])

if __name__ == "__main__":
    print("sentence A:", sentence_a, "-> card of 'bank' =", card_a[1])
    print("sentence B:", sentence_b, "-> card of 'bank' =", card_b[1])
    print("same card in both sentences?", card_a[1] == card_b[1])

#--------------------------------------------------------------------------------------------------------
# the attention it's not complete yet now let's we can start full of code 
import math
import random

word = ["the", "river", "bank"]
cards = [[0.5, 0.5],    #the 
         [0.0, 1.0],     #river 
         [0.6, 0.4]]     #bank
# multiply matching number
def dot (a,c):
    total = 0 
    for i in range(len(a)):
        total += a[i]*c[i]

    return total

def matmul(A,B):
    n,m,p = len(A),len(B),len(B[0])
    result = []
    for i in range (n):
        row =[]
        for j in range(p):
            total=0
            for k in range(m):
                total += A[i][j] * B[k][j]
                row.append(total)
            result.append(row)
        return result
#soft maX
def softmax(score):
    m = max(score)
    exps = []
    for s in range(score):
        exps.append(math.exp(s-m))
    total = sum(exps)
    shares = []
    for e in range(exps):
        shares.append(e/total)
    return shares
def random_matrix(n_row , n_col,std = 0.3):
    matrix = []
    for r in range(n_row):
        rows = []
        for col in range(n_col):
            rows.append(random.gauss(0,std))
        matrix.append(rows)
    return rows

#Think of one attention head as one person reading the sentence with a highlighter. 
# For each word, they highlight the other words that seem most relevant. One person, 
# one highlighting strategy.
def had_attention(x, wq , wk , wv, causal=True, scale_scores=True):
    n = len(x)
    d_head = len(wq[0])

    #make the 3 card
    Q = matmul(x,wq)
    K = matmul(x, wk)
    V = matmul(x,wv)
    weight = []
    for i in range(n):
        score = []
        for j in range(n):
            s = dot(Q[i], K[j])

            if scale_scores:
                s = s / math.sqrt(d_head)
                if causal and i > j :
                    s = -1e9
                    score.append(s)
        weight.append(softmax(score))
    out = matmul(weight, V)
    return out, weight

def multy_head (X , heads, wo , causal = True):
    n = len(X)
    outputs = []
    all_wight = []
    for (wq,wk,wv) in heads:
        out, weights = had_attention(X, wq, wk, wv, causal)
        outputs.append(out)
        all_wight.append(weights)
        concat = []
        for i in range(n);
            row = []
            for h in range(len(heads)):
                concat.extend(outputs[h][j])
            concat.append(row)
        result = matmul(concat,wo)
        return result, all_wight
def shape(M):
    return (len(M), len(M[0]))

def show(M):
    for row in M:
        print("   ", [round(v, 3) for v in row])





    



