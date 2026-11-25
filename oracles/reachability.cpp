// Exact minimum-loss charts for the paired canonical TD and arity-specific BU.
// Python supplies integer labels; no neural scores or completion rollouts enter.
#include <algorithm>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
using namespace std;
namespace {
constexpr int INF = 1000000000;
struct Action { int kind, label, arity, root; };
struct Cell { int cost=INF, first=-1; };
void improve(Cell &cell, int cost, int first) {
    if (cost < cell.cost || (cost == cell.cost && first < cell.first)) cell={cost,first};
}
struct Query {
    int system,n,q,u,base,s;
    vector<Action> actions;
    map<tuple<int,int,int>,int> gold;
    vector<vector<int>> atoms,frames;
    int remaining(int label,int l,int r) const {
        auto it=gold.find({label,l,r}); return it==gold.end()?0:it->second;
    }
    Query(const int *data,int length) {
        int pos=0;
        auto get=[&](){ if(pos>=length) throw runtime_error("short input"); return data[pos++]; };
        system=get();n=get();q=get();u=get();base=get();int na=get(),ng=get();s=get();int m=get(),d=get();
        if(n<1 || q<0 || q>n || u<0 || na<1 || ng<0 || s<0 || m<0 || d<0) throw runtime_error("header");
        for(int i=0;i<na;i++) actions.push_back({get(),get(),get(),get()});
        for(int i=0;i<ng;i++) {int lab=get(),l=get(),r=get(),c=get();gold[{lab,l,r}]=c;}
        for(int i=0;i<m;i++) atoms.push_back({get(),get(),get()});
        for(int i=0;i<d;i++) frames.push_back({get(),get(),get()});
        if(pos!=length) throw runtime_error("long input");
    }
    Cell bu() {
        int m=atoms.size(),shift=-1,K=0;
        map<int,vector<int>> reductions;
        map<int,int> unary;
        vector<int> roots;
        for(int a=0;a<(int)actions.size();a++) {
            auto x=actions[a];
            if(x.kind==0) shift=a;
            if(x.kind!=1) continue;
            K=max(K,x.arity);
            if(x.root) roots.push_back(a);
            else {
                reductions[x.arity].push_back(a);
                if(x.arity==1) unary.emplace(x.label,a);
            }
        }
        if(m<1 || s>m || shift<0) return {};
        K=min(K,m);
        int width=m+1;
        vector<Cell> c(width*width),f(width*width*(K+1));
        auto C=[&](int i,int j)->Cell& {return c[i*width+j];};
        auto F=[&](int i,int j,int k)->Cell& {return f[(i*width+j)*(K+1)+k];};
        for(int len=1;len<=m;len++) for(int i=0;i+len<=m;i++) {
            int j=i+len,l=atoms[i][0],r=atoms[j-1][1];
            int matches=0;
            for(auto [lab,a]:unary) matches+=remaining(lab,l,r);
            auto first_unary=[&](int used) {
                int first=INF;
                for(auto [lab,a]:unary)
                    if(remaining(lab,l,r)-(lab==used)>0) first=min(first,a);
                return first==INF?-1:first;
            };
            if(len==1) {
                Cell atom={0,i<s?-1:shift};
                if(j>=s) {
                    int gain=min(max(0,u+1-atoms[i][2]),matches);
                    atom.cost-=gain;
                    if(gain && atom.first<0) atom.first=first_unary(-1);
                }
                C(i,j)=atom;
            }
            for(int k=2;k<=min(K,len);k++) {
                Cell &forest=F(i,j,k);
                for(int t=i+1;t<=j-k+1;t++) {
                    auto left=C(i,t),right=F(t,j,k-1);
                    if(left.cost>=INF || right.cost>=INF) continue;
                    improve(forest,left.cost+right.cost,left.first>=0?left.first:right.first);
                }
                if(j<s || forest.cost>=INF) continue;
                auto it=reductions.find(k);
                if(it==reductions.end()) continue;
                for(int a:it->second) {
                    int lab=actions[a].label;
                    bool hit=remaining(lab,l,r)>0;
                    int used=hit && unary.count(lab)?lab:-1;
                    int gain=min(u+1,matches-(used>=0));
                    int cost=forest.cost+(hit?-1:1)-gain;
                    improve(C(i,j),cost,forest.first>=0?forest.first:a);
                }
            }
            if(K) F(i,j,1)=C(i,j);
        }
        Cell answer;
        for(int a:roots) {
            int k=actions[a].arity;
            if(k>K) continue;
            Cell value=F(0,m,k);
            if(value.cost<INF) improve(answer,base+value.cost,value.first>=0?value.first:a);
        }
        return answer;
    }
    struct Node {
        int l,r,count=0,total=0,height=0;
        vector<pair<int,int>> labels;
        vector<int> children,dp;
    };
    vector<Node> nodes;
    vector<int> roots;
    map<int,int> nt;
    map<pair<int,int>,int> node_by_span;
    vector<int> contained;
    map<tuple<int,int,int>,int> bounded;
    int W;
    int value(int v,int h,int reserved=0) const {
        if(h<0) return -INF;
        const auto &x=nodes[v];
        if(!reserved) return h>=x.height?x.total:x.dp[h];
        int best=0;
        for(int t=0;t<=min(h,x.count-reserved);t++) {
            int score=t;
            for(int child:x.children) score+=value(child,h-t);
            best=max(best,score);
        }
        return best;
    }
    int inside(int v,int a,int b,int h) const {
        const auto &x=nodes[v];
        if(x.r<=a || x.l>=b) return 0;
        if(x.l>=a && x.r<=b) return value(v,h);
        int result=0;
        for(int child:x.children) result+=inside(child,a,b,h);
        return result;
    }
    int forest(int a,int b,int h,int reserved=0) {
        if(a==b) return 0;
        if(h<0) return -INF;
        int result;
        int height=0;
        for(int v:roots) height=max(height,nodes[v].height);
        if(h>=height) result=contained[a*W+b];
        else {
            auto key=make_tuple(a,b,h);
            auto it=bounded.find(key);
            if(it!=bounded.end()) result=it->second;
            else {
                result=0;
                for(int v:roots) result+=inside(v,a,b,h);
                bounded[key]=result;
            }
        }
        if(reserved) {
            auto it=node_by_span.find({a,b});
            if(it==node_by_span.end()) throw runtime_error("reservation");
            int v=it->second;
            result+=value(v,h,reserved)-value(v,h);
        }
        return result;
    }
    // First selected gold opening in an optimal fresh forest; (-1,-1) means
    // no opening. Skipped ancestors do not consume the remaining depth.
    pair<int,int> first_node(int v,int a,int b,int h,const map<int,int> &reserved) const {
        const auto &x=nodes[v];
        if(x.r<=a || x.l>=b || h==0) return {-1,-1};
        if(x.l>=a && x.r<=b) {
            int reserve=0;
            if(x.l==a && x.r==b) for(auto [lab,c]:reserved) reserve+=c;
            int optimum=value(v,h,reserve),chosen=0;
            // Prefer a larger matching unary prefix on ties.
            for(int t=0;t<=min(h,x.count-reserve);t++) {
                int score=t;
                for(int child:x.children) score+=value(child,h-t);
                if(score==optimum) chosen=t;
            }
            if(chosen) {
                int action=INF;
                for(auto [lab,count]:x.labels) {
                    auto it=reserved.find(lab);
                    int used=x.l==a && x.r==b && it!=reserved.end()?it->second:0;
                    if(count>used) action=min(action,nt.at(lab));
                }
                if(action==INF) throw runtime_error("witness");
                return {x.l,action};
            }
        }
        for(int child:x.children) {
            auto result=first_node(child,a,b,h,reserved);
            if(result.first>=0) return result;
        }
        return {-1,-1};
    }
    int first_forest(int a,int b,int h,int shift,const map<int,int> &reserved) const {
        for(int v:roots) {
            auto result=first_node(v,a,b,h,reserved);
            if(result.first>=0) return result.first==a?result.second:shift;
        }
        return shift;
    }
    void prepare_gold(int M) {
        map<pair<int,int>,vector<pair<int,int>>> spans;
        for(auto [key,count]:gold) {
            auto [lab,l,r]=key;
            if(l>=q && nt.count(lab)) spans[{l,r}].push_back({lab,count});
        }
        vector<pair<int,int>> order;
        for(auto [span,labels]:spans) order.push_back(span);
        sort(order.begin(),order.end(),[](auto a,auto b){return a.first!=b.first?a.first<b.first:a.second>b.second;});
        vector<int> stack;
        for(auto span:order) {
            Node x; x.l=span.first;x.r=span.second;x.labels=spans[span];
            for(auto [lab,c]:x.labels) x.count+=c;
            while(!stack.empty() && nodes[stack.back()].r<=x.l) stack.pop_back();
            int v=nodes.size();
            if(!stack.empty()) {
                if(nodes[stack.back()].r<x.r) throw runtime_error("nonlaminar gold");
                nodes[stack.back()].children.push_back(v);
            } else roots.push_back(v);
            nodes.push_back(x);node_by_span[span]=v;stack.push_back(v);
        }
        for(int v=(int)nodes.size()-1;v>=0;v--) {
            auto &x=nodes[v];x.total=x.count;
            int child_height=0;
            for(int child:x.children) {x.total+=nodes[child].total;child_height=max(child_height,nodes[child].height);}
            x.height=x.count+child_height;
            x.dp.resize(x.height+1);
            for(int h=0;h<=x.height;h++) {
                int best=0;
                for(int t=0;t<=min(x.count,h);t++) {
                    int score=t;
                    for(int child:x.children) score+=value(child,h-t);
                    best=max(best,score);
                }
                x.dp[h]=best;
            }
        }
        W=n+1;contained.assign(W*W,0);
        for(const auto &x:nodes) contained[x.l*W+x.r]=x.count;
        for(int a=n-1;a>=0;a--) for(int b=a+1;b<=n;b++)
            contained[a*W+b]+=contained[(a+1)*W+b]+contained[a*W+b-1]-contained[(a+1)*W+b-1];
    }
    Cell td() {
        int shift=-1,reduce=-1,finish=-1,root=-1;
        for(int a=0;a<(int)actions.size();a++) {
            auto x=actions[a];
            if(x.kind==0) shift=a;
            if(x.kind==3) reduce=a;
            if(x.kind==4) finish=a;
            if(x.kind==2) {
                if(x.root) {if(root<0) root=a;}
                else nt.emplace(x.label,a);
            }
        }
        if(shift<0 || reduce<0 || finish<0 || root<0) return {};
        int D=frames.size(),M=(n+1)*(u+2)+1;
        if(D>M) return {};
        prepare_gold(M);
        if(!D) {
            if(q==0) return {base-forest(0,n,M-1),root};
            if(q==n) return {base,finish};
            return {};
        }
        vector<vector<int>> dp(D,vector<int>(W,INF));
        vector<vector<pair<int,int>>> choice(D,vector<pair<int,int>>(W,{-1,-1}));
        // Consecutive groups of existing frames close at strictly increasing
        // boundaries. Grouping equal ends preserves multiset unary matches.
        for(int d=0;d<D;d++) for(int r=q+1;r<=n;r++) {
            int cost=0,reserve=0;
            map<pair<int,int>,int> used;
            for(int j=d;j>=0;j--) {
                if(j) {
                    int lab=frames[j][0],l=frames[j][1];
                    int count=++used[{lab,l}];
                    bool hit=count<=remaining(lab,l,r);
                    cost+=hit?-1:1;
                    if(l==q && hit && nt.count(lab)) reserve++;
                }
                if((j==0 && r!=n) || (j>0 && r==n)) continue;
                int tail=j==0?0:dp[j-1][r];
                if(tail>=INF) continue;
                for(int a=q;a<r;a++) {
                    int candidate=cost+tail-forest(a,r,M-d-1,a==q?reserve:0);
                    if(candidate<dp[d][a]) {dp[d][a]=candidate;choice[d][a]={j,r};}
                }
            }
        }
        int d=D-1,best=dp[d][q];
        auto [j,r]=choice[d][q];
        bool zero=false;
        if(frames.back()[2]>0) {
            int cost=0;map<pair<int,int>,int> used;
            for(int jj=d;jj>=0;jj--) {
                if(jj) {
                    int lab=frames[jj][0],l=frames[jj][1],count=++used[{lab,l}];
                    cost+=count<=remaining(lab,l,q)?-1:1;
                }
                if((jj==0 && q!=n) || (jj>0 && q==n)) continue;
                int tail=jj==0?0:dp[jj-1][q];
                if(tail<INF && cost+tail<best) {best=cost+tail;j=jj;r=q;zero=true;}
            }
        }
        if(best>=INF) return {};
        if(zero) return {base+best,reduce};
        map<int,int> reserved;
        for(int k=j;k<=d;k++) if(k && frames[k][1]==q) {
            int lab=frames[k][0];
            if(nt.count(lab)) reserved[lab]=min(reserved[lab]+1,remaining(lab,q,r));
        }
        return {base+best,first_forest(q,r,M-D,shift,reserved)};
    }
};
}
extern "C" int r1_query(const int *data,int length,int *result) {
    try {
        Query query(data,length);
        Cell answer=query.system==0?query.bu():query.td();
        result[0]=answer.cost;result[1]=answer.first;
        return 0;
    } catch(...) { return 1; }
}
