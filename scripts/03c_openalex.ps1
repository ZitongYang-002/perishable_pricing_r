$ErrorActionPreference = "Continue"
$queries = @(
  "Optimal dynamic pricing of inventories with stochastic demand over finite horizons",
  "Periodic pricing of seasonal products in retailing",
  "Dynamic pricing and learning: historical origins, current research, and new directions",
  "Dynamic pricing in the presence of inventory considerations",
  "Optimal pricing of seasonal products in the presence of forward-looking consumers",
  "Analytics for an online retailer: demand estimation and pricing",
  "Coordinating inventory control and pricing strategies with random demand and fixed ordering cost"
)
$all = @()
foreach ($q in $queries) {
  $enc = [uri]::EscapeDataString($q)
  $url = "https://api.openalex.org/works?filter=title.search:$enc&per-page=3&select=doi,title,publication_year,authorships,primary_location,type"
  try {
    $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 45 -Headers @{"User-Agent"="research-agent/1.0 (mailto:research@example.org)"}
    $obj = $resp.Content | ConvertFrom-Json
    $hits = @()
    foreach ($it in $obj.results) {
      $auth = @()
      if ($it.authorships) { foreach ($a in $it.authorships) { $auth += $a.author.display_name } }
      $venue = $null
      if ($it.primary_location -and $it.primary_location.source) { $venue = $it.primary_location.source.display_name }
      $hits += [pscustomobject]@{
        title = $it.title
        authors = $auth
        year = $it.publication_year
        venue = $venue
        doi = $it.doi
        type = $it.type
      }
    }
    $all += [pscustomobject]@{ query = $q; hits = $hits }
    Write-Output "Q: $($q.Substring(0,[Math]::Min(52,$q.Length)))"
    foreach ($h in $hits) { Write-Output ("   {0} | {1} | {2} | {3}" -f $h.year, $h.title, $h.venue, $h.doi) }
  } catch {
    $all += [pscustomobject]@{ query = $q; error = $_.Exception.Message }
    Write-Output "FAIL: $q -> $($_.Exception.Message)"
  }
  Start-Sleep -Milliseconds 1200
}
$all | ConvertTo-Json -Depth 6 | Out-File -FilePath "perishable_pricing/data/processed/openalex_check.json" -Encoding utf8
