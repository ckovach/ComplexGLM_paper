
function [out,graph,nfp] = dependencytree(in,get_file_content,maxdepth,doplot,out,depth,nfp)

% [out,graph] = dependencytree(mfile)
%
% Creates a directed graph of dependencies for a given m-file or set of
% files. 
%
% Inputs:
%   mfile - filename or cell array of filenames to analyze.
%
% Outputs:
%   out - struct array containing dependencies of mfile with fields:
%      .filename - name of the file
%      .dependencies - Files that out.filename depends on, as indices into out
%      .serves  -  All files in out that depend on out.filename.
%
%   graph - A matlab digraph object with the graph structure. 
%

%C. Kovach 2021
if ischar(in)
    fqn = which(in);
    if ~isempty(fqn)
        in = {fqn};
    else
        in = {in};
    end
end
in = struct('filename',in,'dependson',[],'serves',[],'index',[],'content','','depth',[]);
% elseif iscell(in)
%     in = struct('filename',in,'dependson',[],'serves',[],'index',[],'content','');
% % else
% %     out = in(1:end-1);
% %     in = out(end);
% end


if nargin < 3 || isempty(maxdepth)
   maxdepth = Inf; 
end

if nargin < 2 || isempty(get_file_content)
    get_file_content = true;
end

if nargin < 6 || isempty(depth)
    depth = 0;
end

if nargin < 7 || isempty(nfp)
    nfp = 0;
end

if nargin < 4 || isempty(doplot)
    doplot = true;
end

if nargin < 5 || isempty(out)
    out = struct('filename',{},'dependson',{},'serves',{},'index',{},'content',{},'depth',{});
end

for k = 1:length(in)
    fns = {out.filename};
    fqn = which(in(k).filename);
    if ~isempty(fqn)
        in(k).filename = fqn;
    end    
    if get_file_content
        in.content = '';
    end
    if ismember(in(k).filename,fns)
        continue
    else 
        out(end+1) = in(k);
        indx = length(out);
        out(end).index = indx;
        if get_file_content
            fid = fopen(out(end).filename,'r');
            out(end).content = fread(fid,'uchar=>char')';
            fclose(fid);
        end
        out(end).depth(end+1) = depth;
        nfp = fprintf([repmat('\b',1,nfp),'\nDepth %i: scanning %s ...'], depth,in(k).filename)-nfp;

        if maxdepth > 1
            deps = matlab.codetools.requiredFilesAndProducts(in(k).filename,'toponly');
        else
            deps = matlab.codetools.requiredFilesAndProducts(in(k).filename);
        end
        if ispc
            deps = regexprep(deps,'/','\\');
        end
        [~,out(end).dependson] = ismember(deps,fns);
        missing = find(~out(end).dependson);
        
        for kk = 1:length(missing)
            [a,b] = ismember(deps{missing(kk)},{out.filename});            
            if a
                out(indx).dependson(missing(kk)) = b;
                out(b).depth = min(out(b).depth,depth+1); %Keep the minimum depth here.
            elseif maxdepth <= 1
                out(end+1).filename = deps{missing(kk)};
                depindx = length(out);
                out(end).dependson = depindx;
                out(end).index = depindx;
                out(indx).dependson(kk) = depindx;
              
            else
                depindx = length(out);
                [out,~,nfp] = dependencytree(deps{missing(kk)},get_file_content,maxdepth-1,false,out,depth+1,nfp);
                out(indx).dependson(missing(kk)) = depindx+1;
            end
        end
    end    
end

if depth ==0
    for k = 1:length(out)
        out(k).serves = find(arrayfun(@(x)any(x.dependson==k),out));
    end
    if nargout > 1 || doplot
        A = arrayfun(@(x)cat(1,x.serves,ones(size(x.serves))*x.index),out,'uniformoutput',false); A = [A{:}];
        B = arrayfun(@(x)cat(1,ones(size(x.dependson))*x.index,x.dependson),out,'uniformoutput',false); B= [B{:}];
        AB = unique(cat(2,A,B)','rows');
        AB(any(AB==0,2),:)=[];
        [~,fn] = fileparts({out.filename});
        fn = regexprep(fn,'_','\\_');
        graph = digraph(fn(AB(:,1)),fn(AB(:,2)),'omitselfloops');
        
    end
    if doplot
        plot(graph)
    end
else
    graph = [];
end
