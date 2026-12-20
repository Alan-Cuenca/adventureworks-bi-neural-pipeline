-- Daily stock snapshot per product. UnitsBalance(t) = UnitsBalance(t-1) + UnitsIn - UnitsOut,
-- and UnitsOut matches the units sold (checked in src/data/validate.py).
SELECT
    i.ProductKey,
    i.MovementDate,
    CAST(i.UnitCost AS decimal(19, 4))        AS UnitCost,
    i.UnitsIn,
    i.UnitsOut,
    i.UnitsBalance
FROM dbo.FactProductInventory AS i
ORDER BY i.ProductKey, i.MovementDate;
