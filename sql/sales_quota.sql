-- Quarterly sales quota per salesperson (163 rows): too few for a neural network, kept for the
-- BI dashboard. Employee names and personal fields are left out.
-- The quota date is the key: the warehouse files the Q2 2011 quota on 2011-07-01 and labels it
-- quarter 3, so CalendarYear + CalendarQuarter repeat for 10 salespeople. Kept as recorded.
SELECT
    q.EmployeeKey,
    CAST(q.Date AS date)                       AS QuotaDate,
    e.SalesTerritoryKey,
    q.CalendarYear,
    q.CalendarQuarter,
    CAST(q.SalesAmountQuota AS decimal(19, 4)) AS SalesAmountQuota
FROM dbo.FactSalesQuota AS q
JOIN dbo.DimEmployee AS e ON e.EmployeeKey = q.EmployeeKey
ORDER BY q.EmployeeKey, q.Date;
