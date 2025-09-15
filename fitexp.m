function [lse,expfit] = fitexp(timebins,y)

%Fit an exponential plus constant

expfit = @(par)par(1)*exp(-par(2).*timebins) + par(3);


for k = 1:size(y,1)
    
    cost = @(par)sum((expfit(par)-y(k,:)).^2);

    lse(k,:) = fminsearch(cost,[1 .1 0]);
end
