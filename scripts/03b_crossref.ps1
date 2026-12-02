$ErrorActionPreference = "Continue"
$queries = @(
  "Optimal dynamic pricing of inventories with stochastic demand over finite horizons",
  "Periodic pricing of seasonal products in retailing",
  "Dynamic pricing and learning: historical origins, current research, and new directions",
  "Dynamic pricing in the presence of inventory considerations: research overview, current practices, and future directions",
  "Optimal pricing of seasonal products in the presence of forward-looking consumers",
  "Analytics for an online retailer: demand estimation and pricing",
  "Coordinating inventory control and pricing strategies with random demand and fixed ordering cost"
)
$all = @()
foreach ($q in $queries) {
  $enc = [uri]::EscapeDataString($q)
  $url = "https://api.crossref.org/works?rows=3&select=DOI,title,author,issued,container-title,type&query.bibliographic=$enc&mailto=research@example.org"
  try {
    $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 40
    $obj = $resp.Content | ConvertFrom-Json
    $hits = @()
    foreach ($it in $obj.message.items) {
      $auth = @()
      if ($it.author) { foreach ($a in $it.author) { $auth += "$($a.family), $($a.given)" } }
      $yr = $null
      if ($it.issued.'date-parts') { $yr = $it.issued.'date-parts'[0][0] }
      $hits += [pscustomobject]@{
        title = @($it.title)[0]
        authors = $auth
        year = $yr
        venue = @($it.'container-title')[0]
        doi = $it.DOI
        type = $it.type
      }
    }
    $all += [pscustomobject]@{ query = $q; hits = $hits }
    Write-Output "Q: $($q.Substring(0,[Math]::Min(55,$q.Length)))"
    foreach ($h in $hits) { Write-Output ("   {0} | {1} | {2} | {3}" -f $h.year, $h.title, $h.venue, $h.doi) }
  } catch {
    $all += [pscustomobject]@{ query = $q; error = $_.Exception.Message }
    Write-Output "FAIL: $q -> $($_.Exception.Message)"
  }
  Start-Sleep -Milliseconds 800
}
$all | ConvertTo-Json -Depth 6 | Out-File -FilePath "perishable_pricing/data/processed/crossref_check.json" -Encoding utf8
