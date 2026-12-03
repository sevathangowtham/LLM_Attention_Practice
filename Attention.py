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
                total += A[i][k] * B[k][j]     # FIXED 1: was A[i][j]; the row of A is matched by k
            row.append(total)                  # FIXED 2: moved out of the k loop (one number per cell)
        result.append(row)                     # FIXED 3: moved out of the j loop (one row per i)
    return result                              # FIXED 4: moved out of the i loop (return only at the end)
#soft maX
def softmax(score):
    m = max(score)
    exps = []
    for s in score:                            # FIXED 5: was range(score); score is a list, loop over it directly
        exps.append(math.exp(s-m))
    total = sum(exps)
    shares = []
    for e in exps:                             # FIXED 6: was range(exps)
        shares.append(e/total)
    return shares
def random_matrix(n_row , n_col,std = 0.3):
    matrix = []
    for r in range(n_row):
        rows = []
        for col in range(n_col):
            rows.append(random.gauss(0,std))
        matrix.append(rows)
    return matrix                              # FIXED 7: was return rows (only the last row); return the whole matrix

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
            if causal and j > i :              # FIXED 8: was i > j (reversed), and FIXED 9: it was inside "if scale_scores"
                s = -1e9
            score.append(s)                    # FIXED 10: was inside the mask "if", so normal scores were never added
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
    concat = []                                # FIXED 11: moved out of the head loop (join AFTER all heads are done)
    for i in range(n):
        row = []
        for h in range(len(heads)):
            row.extend(outputs[h][i])          # FIXED 12: was concat.extend(outputs[h][j]); j does not exist, and it is the row we extend
        concat.append(row)
    result = matmul(concat,wo)                 # FIXED 13: moved out of the loop
    return result, all_wight                   # FIXED 14: moved out of the loop
def shape(M):
    return (len(M), len(M[0]))

def show(M):
    for row in M:
        print("   ", [round(v, 3) for v in row])



if __name__ == "__main__":
    D, N_HEADS = 8, 2
    d_head = D // N_HEADS                      # 4 numbers per head

    # input: 3 cards for "the cat sat" (stand-in for embedding output)
    X = random_matrix(3, D, std=0.5)
    heads = []
    for h in range(N_HEADS):
        heads.append((random_matrix(D, d_head), random_matrix(D, d_head), random_matrix(D, d_head)))
    Wo = random_matrix(N_HEADS * d_head, D)

    out, all_weights = multy_head(X, heads, Wo)
    print("shape in :", shape(X))
    print("shape out:", shape(out), "   (must be the same)\n")

    print("shares of head 0 (row = the word that looks, column = the word it looks at):")
    show(all_weights[0])
    print()

    ok_sum = all(abs(sum(row) - 1) < 1e-9 for w in all_weights for row in w)
    ok_mask = all(w[i][j] < 1e-12 for w in all_weights for i in range(3) for j in range(3) if j > i)
    ok_first = all(abs(w[0][0] - 1) < 1e-9 for w in all_weights)
    print("CHECKS")
    print("  shape out equals shape in            :", "PASS" if shape(out) == shape(X) else "FAIL")
    print("  every row of shares adds up to 1     :", "PASS" if ok_sum else "FAIL")
    print("  future words get a share of 0 (mask) :", "PASS" if ok_mask else "FAIL")
    print("  first word can only look at itself   :", "PASS" if ok_first else "FAIL")

    # the SIMPLE attention from before is a special case: identity weights, no mask, no scaling
    I = [[1.0, 0.0], [0.0, 1.0]]
    cards = [[0.0, 1.0], [0.6, 0.4]]           # river, bank
    simple, w = had_attention(cards, I, I, I, causal=False, scale_scores=False)
    print("\nsimple attention is a special case (identity weights, no mask, no scaling):")
    print("  shares for bank:", [round(v, 3) for v in w[1]], " new card of bank:", [round(v, 3) for v in simple[1]])
    print("  (same as attention_simple.py: [0.47, 0.53] and [0.318, 0.682])")